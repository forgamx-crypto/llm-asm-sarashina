#!/usr/bin/env python3
"""
Export Qwen3-0.6B or Sarashina2.2 (0.5B/1B) BF16 safetensors into a compact,
64-byte aligned, directly mmap-able .asmbin file for pure x86-64 asm-llm.

Formats:
  - v1 (--scale-dtype fp32): BPE tokenizer, FP32 block scales (Qwen3 legacy)
  - v2 (--scale-dtype fp16): BPE tokenizer, FP16 block scales (Qwen3)
  - v3 (SentencePiece Unigram / untied lm_head / optional QK-Norm):
      flags:
        bit 0 (1): FLAG_TIED_EMB    (1=tied lm_head, 0=separate lm_head @ HDR_OFF_LM_HEAD)
        bit 1 (2): FLAG_QK_NORM     (1=per-head QK-Norm, 0=no QK-Norm)
        bit 2 (4): FLAG_FP16_SCALES (1=fp16 block scales, 0=fp32 block scales)
        bit 3 (8): FLAG_UNIGRAM     (1=SentencePiece Unigram tokenizer, 0=GPT-2 BPE)

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - fp16 scales: [K int8 weights][K/32 * 2B fp16 scales] -> stride = K + (K >> 4)
    - fp32 scales: [K int8 weights][K/32 * 4B fp32 scales] -> stride = K + (K >> 3)
"""

import argparse
import glob
import json
import os
import struct
import time
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
VERSION_V3 = 3

FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_UNIGRAM = 8

HEADER_SIZE = 128
TOK_HEADER_SIZE = 64

# BPE hash table (Qwen3)
BPE_HT_BITS = 19
BPE_HT_SIZE = 1 << BPE_HT_BITS  # 524,288 slots
BPE_HT_MASK = BPE_HT_SIZE - 1

# Unigram piece hash table (Sarashina2.2: 102,126 NORMAL pieces)
UNI_HT_BITS = 18
UNI_HT_SIZE = 1 << UNI_HT_BITS  # 262,144 slots (load factor ~0.390)
UNI_HT_MASK = UNI_HT_SIZE - 1
UNI_HT_SHIFT = 64 - UNI_HT_BITS  # 46

FIB_MULT = 0x9E3779B97F4A7C15
FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
UNK_PENALTY = 10.0


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def fnv1a_64(data: bytes) -> int:
    h = FNV_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class SafetensorsReader:
    """Supports single-file or multi-shard safetensors in a model directory."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._files = {}
        self._index = {}  # tensor_name -> (path, meta, data_offset)

        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            shard_names = sorted(set(wmap.values()))
            shard_paths = [os.path.join(model_dir, s) for s in shard_names]
        elif os.path.exists(single_path):
            shard_paths = [single_path]
        else:
            shard_paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not shard_paths:
                raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        self.total_bytes = sum(os.path.getsize(p) for p in shard_paths)
        for p in shard_paths:
            f = open(p, "rb")
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            data_offset = 8 + hdr_len
            self._files[p] = f
            for name, meta in hdr.items():
                if name != "__metadata__":
                    self._index[name] = (p, meta, data_offset)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def read_f32(self, name: str) -> np.ndarray:
        p, meta, data_offset = self._index[name]
        f = self._files[p]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        f.seek(data_offset + start)
        raw = f.read(end - start)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(shape)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


def build_bpe_tokenizer_blob(tok_json_path: str, vocab_size: int) -> tuple[bytes, int]:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype=np.uint32)

    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    ht_keys = np.zeros(BPE_HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(BPE_HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(BPE_HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - BPE_HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & BPE_HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    print(
        f"Tokenizer (BPE): {len(merges)} merges in {BPE_HT_SIZE} slots "
        f"(load={len(merges)/BPE_HT_SIZE:.3f}, avg_probe={total_probes/len(merges):.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(BPE_HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf), BPE_HT_MASK


def build_unigram_tokenizer_blob(sp_model_path: str, vocab_size: int) -> tuple[bytes, int]:
    from sentencepiece import sentencepiece_model_pb2 as pb

    mp = pb.ModelProto()
    with open(sp_model_path, "rb") as f:
        mp.ParseFromString(f.read())

    assert len(mp.pieces) == vocab_size, f"tokenizer.model vocab {len(mp.pieces)} != config {vocab_size}"
    assert mp.trainer_spec.model_type == 1, f"Expected UNIGRAM (1), got {mp.trainer_spec.model_type}"

    byte_to_tok = np.zeros(256, dtype=np.uint32)
    byte_seen = [False] * 256

    tok_dec = [b""] * vocab_size   # decoded output bytes ('▁'->' ', <0xNN>->raw byte, control->empty)
    norm_raw = [b""] * vocab_size  # raw NORMAL piece UTF-8 bytes (with '▁') for Viterbi HT verify

    ht_hashes = np.zeros(UNI_HT_SIZE, dtype=np.uint64)
    ht_tok_id = np.full(UNI_HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)
    ht_score = np.zeros(UNI_HT_SIZE, dtype=np.float32)

    min_score = 0.0
    max_piece_bytes = 0
    max_piece_chars = 0
    n_normal = 0
    max_probe = 0
    total_probes = 0
    hash_collisions = 0
    seen_hashes = {}

    for tid, p in enumerate(mp.pieces):
        ptype = p.type
        if ptype == 1:  # NORMAL
            piece_str = p.piece
            raw_b = piece_str.encode("utf-8")
            dec_b = piece_str.replace("\u2581", " ").encode("utf-8")
            tok_dec[tid] = dec_b
            norm_raw[tid] = raw_b

            sc = float(np.float32(p.score))
            if sc < min_score:
                min_score = sc
            if len(raw_b) > max_piece_bytes:
                max_piece_bytes = len(raw_b)
            if len(piece_str) > max_piece_chars:
                max_piece_chars = len(piece_str)

            h = fnv1a_64(raw_b)
            if h in seen_hashes:
                hash_collisions += 1
            seen_hashes[h] = tid

            slot = ((h * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> UNI_HT_SHIFT
            probes = 1
            while ht_tok_id[slot] != 0xFFFFFFFF:
                slot = (slot + 1) & UNI_HT_MASK
                probes += 1
            ht_hashes[slot] = h
            ht_tok_id[slot] = tid
            ht_score[slot] = np.float32(sc)
            n_normal += 1
            total_probes += probes
            if probes > max_probe:
                max_probe = probes
        elif ptype == 6:  # BYTE (<0xNN>)
            assert p.piece.startswith("<0x") and p.piece.endswith(">") and len(p.piece) == 6
            bval = int(p.piece[3:5], 16)
            byte_to_tok[bval] = tid
            byte_seen[bval] = True
            tok_dec[tid] = bytes([bval])
        else:
            # CONTROL (3) or UNKNOWN (2): empty decoded output
            tok_dec[tid] = b""

    assert all(byte_seen), "Missing byte fallback tokens in tokenizer.model"
    unk_score = float(np.float32(min_score - UNK_PENALTY))

    # Build tok_offsets / tok_bytes (decoded)
    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_dec[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # Build norm_offsets / norm_bytes (raw NORMAL piece UTF-8 for exact HT verification)
    norm_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    nchunks = []
    ncur = 0
    for tid in range(vocab_size):
        b = norm_raw[tid]
        norm_offsets[tid] = ncur
        nchunks.append(b)
        ncur += len(b)
    norm_offsets[vocab_size] = ncur
    norm_bytes = b"".join(nchunks)

    # Pack UnigramHTEntry (16 bytes each: uint64 hash, uint32 tok_id, float32 score)
    ht_dtype = np.dtype([("hash", "<u8"), ("tok_id", "<u4"), ("score", "<f4")])
    ht_arr = np.empty(UNI_HT_SIZE, dtype=ht_dtype)
    ht_arr["hash"] = ht_hashes
    ht_arr["tok_id"] = ht_tok_id
    ht_arr["score"] = ht_score
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_b2t = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_b2t + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_ht = align64(off_tok_bytes + len(tok_bytes))
    off_norm_offsets = align64(off_ht + len(ht_bytes))
    off_norm_bytes = align64(off_norm_offsets + norm_offsets.nbytes)
    total_tok_size = align64(off_norm_bytes + len(norm_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQQQfIII",
        buf,
        0,
        off_b2t,
        off_tok_offsets,
        off_tok_bytes,
        off_ht,
        off_norm_offsets,
        off_norm_bytes,
        unk_score,
        UNI_HT_SHIFT,
        max_piece_bytes,
        max_piece_chars,
    )
    buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    buf[off_norm_offsets : off_norm_offsets + norm_offsets.nbytes] = norm_offsets.tobytes()
    buf[off_norm_bytes : off_norm_bytes + len(norm_bytes)] = norm_bytes

    print(
        f"Tokenizer (Unigram): {n_normal:,} pieces in {UNI_HT_SIZE:,} slots "
        f"(load={n_normal/UNI_HT_SIZE:.3f}, avg_probe={total_probes/n_normal:.2f}, "
        f"max_probe={max_probe}, 64b_collisions={hash_collisions}), "
        f"max_chars={max_piece_chars}, max_bytes={max_piece_bytes}, unk_score={unk_score:.4f}"
    )
    print(
        f"  tok_bytes={len(tok_bytes):,} B, norm_bytes={len(norm_bytes):,} B, "
        f"ht={len(ht_bytes):,} B, total_tok_section={total_tok_size:,} B ({total_tok_size/(1024**2):.2f} MiB)"
    )
    return bytes(buf), UNI_HT_MASK


def export_model(model_dir: str, out_path: str, max_seq_len: int = 4096, scale_dtype: str = "fp16"):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", dim // n_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    reader = SafetensorsReader(model_dir)
    has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in reader

    sp_path = os.path.join(model_dir, "tokenizer.model")
    tj_path = os.path.join(model_dir, "tokenizer.json")
    use_unigram = os.path.exists(sp_path) and not os.path.exists(tj_path)

    if use_unigram or (not tie_emb) or (not has_qk_norm):
        version = VERSION_V3
    else:
        version = VERSION_V2 if use_fp16 else VERSION_V1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if use_unigram:
        tok_blob, ht_mask = build_unigram_tokenizer_blob(sp_path, vocab_size)
    else:
        tok_blob, ht_mask = build_bpe_tokenizer_blob(tj_path, vocab_size)

    # EOS token IDs
    eos_cfg = cfg.get("eos_token_id", 2 if use_unigram else 151645)
    if isinstance(eos_cfg, list):
        eos_1 = int(eos_cfg[0])
        eos_2 = int(eos_cfg[1]) if len(eos_cfg) > 1 else eos_1
    else:
        eos_1 = int(eos_cfg)
        eos_2 = eos_1 if use_unigram else 151643

    print(
        f"Model config: dim={dim}, hidden={hidden_dim}, layers={n_layers}, "
        f"heads={n_heads}Q/{n_kv_heads}KV, head_dim={head_dim}, vocab={vocab_size}, "
        f"tie_emb={tie_emb}, qk_norm={has_qk_norm}, unigram={use_unigram}, "
        f"rms_eps={rms_norm_eps}, rope_theta={rope_theta}, eos=({eos_1},{eos_2})"
    )

    try:
        with open(out_path, "wb") as out:
            # Reserve 128-byte header
            out.write(b"\x00" * HEADER_SIZE)

            # 1. Tokenizer section
            off_tokenizer = pad64(out)
            out.write(tok_blob)

            # 2. Embeddings
            off_embed = pad64(out)
            emb = reader.read_f32("model.embed_tokens.weight")
            assert emb.shape == (vocab_size, dim), f"Unexpected embed shape {emb.shape}"
            if "lm_head.weight" in reader and tie_emb:
                lmh = reader.read_f32("lm_head.weight")
                max_diff = float(np.max(np.abs(emb - lmh)))
                assert max_diff == 0.0, f"tie_word_embeddings=True but diff={max_diff}"
                print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
                del lmh
            print(f"Quantizing embed_tokens {emb.shape} -> Q8_0 (scale_dtype={scale_dtype}, v{version})...")
            out.write(quantize_matrix_q8_0_row_split(emb, scale_dtype=scale_dtype))
            del emb

            # 3. Transformer layers (fixed 64-byte aligned stride)
            off_layers = pad64(out)
            layer_stride = 0
            for l in range(n_layers):
                layer_start = pad64(out)
                prefix = f"model.layers.{l}"

                in_norm = reader.read_f32(f"{prefix}.input_layernorm.weight")
                post_norm = reader.read_f32(f"{prefix}.post_attention_layernorm.weight")
                assert in_norm.shape == (dim,)
                assert post_norm.shape == (dim,)

                out.write(in_norm.astype("<f4").tobytes())
                if has_qk_norm:
                    q_norm = reader.read_f32(f"{prefix}.self_attn.q_norm.weight")
                    k_norm = reader.read_f32(f"{prefix}.self_attn.k_norm.weight")
                    assert q_norm.shape == (head_dim,)
                    assert k_norm.shape == (head_dim,)
                    out.write(q_norm.astype("<f4").tobytes())
                    out.write(k_norm.astype("<f4").tobytes())
                out.write(post_norm.astype("<f4").tobytes())

                # 7 Q8_0 projection matrices in fixed order
                proj_specs = [
                    (f"{prefix}.self_attn.q_proj.weight", (n_heads * head_dim, dim)),
                    (f"{prefix}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim)),
                    (f"{prefix}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim)),
                    (f"{prefix}.self_attn.o_proj.weight", (dim, n_heads * head_dim)),
                    (f"{prefix}.mlp.gate_proj.weight", (hidden_dim, dim)),
                    (f"{prefix}.mlp.up_proj.weight", (hidden_dim, dim)),
                    (f"{prefix}.mlp.down_proj.weight", (dim, hidden_dim)),
                ]
                for name, expected_shape in proj_specs:
                    pad64(out)
                    mat = reader.read_f32(name)
                    assert mat.shape == expected_shape, f"{name}: got {mat.shape}, expected {expected_shape}"
                    out.write(quantize_matrix_q8_0_row_split(mat, scale_dtype=scale_dtype))

                layer_end = pad64(out)
                this_stride = layer_end - layer_start
                if l == 0:
                    layer_stride = this_stride
                else:
                    assert this_stride == layer_stride, f"Layer {l} stride {this_stride} != {layer_stride}"

                if (l + 1) % 6 == 0 or l == n_layers - 1:
                    print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

            # 4. Final RMSNorm
            off_final_norm = pad64(out)
            final_norm = reader.read_f32("model.norm.weight")
            assert final_norm.shape == (dim,)
            out.write(final_norm.astype("<f4").tobytes())

            # 5. Untied LM head (if tie_word_embeddings == false)
            off_lm_head = 0
            if not tie_emb:
                off_lm_head = pad64(out)
                lmh = reader.read_f32("lm_head.weight")
                assert lmh.shape == (vocab_size, dim), f"Unexpected lm_head shape {lmh.shape}"
                print(f"Quantizing untied lm_head {lmh.shape} -> Q8_0 (scale_dtype={scale_dtype})...")
                out.write(quantize_matrix_q8_0_row_split(lmh, scale_dtype=scale_dtype))
                del lmh

            file_size = pad64(out)

            # Write 128-byte header
            flags = (
                (FLAG_TIED_EMB if tie_emb else 0)
                | (FLAG_QK_NORM if has_qk_norm else 0)
                | (FLAG_FP16_SCALES if use_fp16 else 0)
                | (FLAG_UNIGRAM if use_unigram else 0)
            )
            header = struct.pack(
                "<4sIIIIIIIIIffIIIIQQQQQQQ8s",
                MAGIC,
                version,
                dim,
                hidden_dim,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                max_seq_len,
                rms_norm_eps,
                rope_theta,
                eos_1,
                eos_2,
                ht_mask,
                flags,
                off_tokenizer,
                off_embed,
                off_layers,
                layer_stride,
                off_final_norm,
                file_size,
                off_lm_head,
                b"\x00" * 8,
            )
            assert len(header) == HEADER_SIZE
            out.seek(0)
            out.write(header)
    finally:
        reader.close()

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (scale_dtype={scale_dtype}, flags=0x{flags:x})")
    print(f"  Source BF16  : {reader.total_bytes:,} bytes ({reader.total_bytes / (1024**2):.2f} MiB)")
    print(f"  Exported size: {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  Compression  : {file_size / reader.total_bytes * 100:.2f}% of BF16 safetensors")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  off_lm_head  : {off_lm_head:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export Qwen3 / Sarashina2.2 safetensors to .asmbin Q8_0")
    ap.add_argument("--model-dir", default="models/sarashina2.2-0.5b-bf16", help="Directory containing config.json, *.safetensors, tokenizer.model/tokenizer.json")
    ap.add_argument("--out", default="models/sarashina2.2-0.5b-q8_0.asmbin", help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16", help="Per-block Q8_0 scale dtype (fp16 compact, fp32 legacy)")
    args = ap.parse_args()
    export_model(args.model_dir, args.out, args.max_seq_len, scale_dtype=args.scale_dtype)


if __name__ == "__main__":
    main()
