#!/usr/bin/env python3
"""
Independent Python/NumPy reference implementation & conversion verifier for
.asmbin v1/v2 (Qwen3 BPE) and v3 (Sarashina2.2 SentencePiece Unigram, untied lm_head, no QK-Norm).

Verifies:
  1. .asmbin v3 header integrity and Q8_0 dequantization accuracy vs original BF16 safetensors
  2. .asmbin Unigram Viterbi DP tokenizer (using exact binary hash table) vs official SentencePiece
  3. End-to-end forward pass & greedy generation:
       - Original BF16->FP32 NumPy reference (from safetensors directly)
       - .asmbin Q8_0 (FP32 activations)
       - .asmbin Q8_0xQ8_0 (INT8 activations, matching FAST_Q8=1 AVX2 kernel)
"""

import argparse
import glob
import json
import math
import mmap
import os
import struct
import time
import numpy as np

FIB_MULT = 0x9E3779B97F4A7C15
FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
BPE_HT_BITS = 19

FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_UNIGRAM = 8


def align64(n: int) -> int:
    return (n + 63) & ~63


def fnv1a_64(data: bytes) -> int:
    h = FNV_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def metrics(a: np.ndarray, b: np.ndarray):
    a_flat = a.ravel()
    b_flat = b.ravel()
    n = a_flat.size
    chunk = 1 << 20  # 1M floats = 4 MB per chunk (low peak RAM!)
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    dot_ab = 0.0
    na2 = 0.0
    nb2 = 0.0
    for i in range(0, n, chunk):
        aa = a_flat[i : i + chunk].astype(np.float64)
        bb = b_flat[i : i + chunk].astype(np.float64)
        d = np.abs(aa - bb)
        m = float(np.max(d))
        if m > max_abs:
            max_abs = m
        sum_abs += float(np.sum(d))
        sum_sq += float(np.sum(d * d))
        dot_ab += float(np.dot(aa, bb))
        na2 += float(np.dot(aa, aa))
        nb2 += float(np.dot(bb, bb))
    mean_abs = sum_abs / n
    rmse = math.sqrt(sum_sq / n)
    cos = dot_ab / (math.sqrt(na2) * math.sqrt(nb2) + 1e-30)
    return max_abs, mean_abs, rmse, cos


class AsmBinModel:
    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = memoryview(self._mm)

        hdr = struct.unpack_from("<4sIIIIIIIIIffIIIIQQQQQQQ", self.buf, 0)
        assert hdr[0] == b"ASML", f"Bad magic: {hdr[0]}"
        assert hdr[1] in (1, 2, 3), f"Bad version: {hdr[1]}"
        (
            self.magic,
            self.version,
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.vocab_size,
            self.max_seq_len,
            self.rms_norm_eps,
            self.rope_theta,
            self.eos_1,
            self.eos_2,
            self.ht_mask,
            self.flags,
            self.off_tokenizer,
            self.off_embed,
            self.off_layers,
            self.layer_stride,
            self.off_final_norm,
            self.file_size,
            self.off_lm_head,
        ) = hdr

        self.tied_emb = bool(self.flags & FLAG_TIED_EMB)
        self.has_qk_norm = bool(self.flags & FLAG_QK_NORM)
        self.fp16_scales = bool(self.flags & FLAG_FP16_SCALES) or (self.version >= 2)
        self.is_unigram = bool(self.flags & FLAG_UNIGRAM)
        self.scale_bytes = 2 if self.fp16_scales else 4
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self._load_tokenizer()
        self._load_weights()

    def close(self):
        self.layers.clear()
        for attr in (
            "emb_q", "emb_s", "lm_head_q", "lm_head_s", "final_norm",
            "byte_to_tok", "tok_offsets", "norm_offsets",
            "ht", "ht_keys", "ht_merged", "ht_rank",
            "uht", "uht_hashes", "uht_tok_id", "uht_score",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        self.buf.release()
        self._mm.close()
        self._f.close()

    def _load_tokenizer(self):
        base = self.off_tokenizer
        if self.is_unigram:
            (
                off_b2t, off_offs, off_bytes, off_ht,
                off_norm_offs, off_norm_bytes,
                self.unk_score, self.ht_shift,
                self.max_piece_bytes, self.max_piece_chars,
            ) = struct.unpack_from("<QQQQQQfIII", self.buf, base)
            self.byte_to_tok = np.frombuffer(self.buf, dtype="<u4", count=256, offset=base + off_b2t)
            self.tok_offsets = np.frombuffer(self.buf, dtype="<u4", count=self.vocab_size + 1, offset=base + off_offs)
            self.tok_bytes = bytes(self.buf[base + off_bytes : base + off_bytes + int(self.tok_offsets[-1])])
            self.norm_offsets = np.frombuffer(self.buf, dtype="<u4", count=self.vocab_size + 1, offset=base + off_norm_offs)
            self.norm_bytes = bytes(self.buf[base + off_norm_bytes : base + off_norm_bytes + int(self.norm_offsets[-1])])
            uht_dtype = np.dtype([("hash", "<u8"), ("tok_id", "<u4"), ("score", "<f4")])
            self.uht = np.frombuffer(self.buf, dtype=uht_dtype, count=self.ht_mask + 1, offset=base + off_ht)
            self.uht_hashes = self.uht["hash"]
            self.uht_tok_id = self.uht["tok_id"]
            self.uht_score = self.uht["score"]
        else:
            off_b2t, off_offs, off_bytes, off_ht = struct.unpack_from("<QQQQ", self.buf, base)
            self.byte_to_tok = np.frombuffer(self.buf, dtype="<u4", count=256, offset=base + off_b2t)
            self.tok_offsets = np.frombuffer(self.buf, dtype="<u4", count=self.vocab_size + 1, offset=base + off_offs)
            self.tok_bytes = bytes(self.buf[base + off_bytes : base + off_bytes + int(self.tok_offsets[-1])])
            ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
            self.ht = np.frombuffer(self.buf, dtype=ht_dtype, count=self.ht_mask + 1, offset=base + off_ht)
            self.ht_keys = self.ht["key"]
            self.ht_merged = self.ht["merged_id"]
            self.ht_rank = self.ht["rank"]

    def _view_q8_0(self, offset: int, rows: int, cols: int):
        nb = cols // 32
        row_stride = cols + nb * self.scale_bytes
        raw = np.frombuffer(self.buf, dtype=np.uint8, count=rows * row_stride, offset=offset).reshape(rows, row_stride)
        q = raw[:, :cols].view(np.int8)
        if self.fp16_scales:
            s = np.ascontiguousarray(raw[:, cols:]).view("<f2").reshape(rows, nb).astype(np.float32)
        else:
            s = np.ascontiguousarray(raw[:, cols:]).view("<f4").reshape(rows, nb)
        return q, s

    def dequant_matrix(self, q: np.ndarray, s: np.ndarray) -> np.ndarray:
        M, K = q.shape
        return (q.reshape(M, K // 32, 32).astype(np.float32) * s[:, :, None]).reshape(M, K)

    def _load_weights(self):
        self.emb_q, self.emb_s = self._view_q8_0(self.off_embed, self.vocab_size, self.dim)
        self.final_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=self.off_final_norm)
        if self.tied_emb or self.off_lm_head == 0:
            self.lm_head_q, self.lm_head_s = self.emb_q, self.emb_s
        else:
            self.lm_head_q, self.lm_head_s = self._view_q8_0(self.off_lm_head, self.vocab_size, self.dim)

        self.layers = []
        for l in range(self.n_layers):
            pos = self.off_layers + l * self.layer_stride
            in_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=pos)
            pos += self.dim * 4
            if self.has_qk_norm:
                q_norm = np.frombuffer(self.buf, dtype="<f4", count=self.head_dim, offset=pos)
                pos += self.head_dim * 4
                k_norm = np.frombuffer(self.buf, dtype="<f4", count=self.head_dim, offset=pos)
                pos += self.head_dim * 4
            else:
                q_norm = None
                k_norm = None
            post_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=pos)
            pos += self.dim * 4

            def next_mat(rows, cols):
                nonlocal pos
                pos = align64(pos)
                mat = self._view_q8_0(pos, rows, cols)
                pos += rows * (cols + (cols // 32) * self.scale_bytes)
                return mat

            self.layers.append(
                {
                    "in_norm": in_norm,
                    "q_norm": q_norm,
                    "k_norm": k_norm,
                    "post_norm": post_norm,
                    "q_proj": next_mat(self.q_dim, self.dim),
                    "k_proj": next_mat(self.kv_dim, self.dim),
                    "v_proj": next_mat(self.kv_dim, self.dim),
                    "o_proj": next_mat(self.dim, self.q_dim),
                    "gate_proj": next_mat(self.hidden_dim, self.dim),
                    "up_proj": next_mat(self.hidden_dim, self.dim),
                    "down_proj": next_mat(self.dim, self.hidden_dim),
                }
            )

    def uht_lookup(self, sub: bytes):
        h = fnv1a_64(sub)
        slot = ((h * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> self.ht_shift
        sub_len = len(sub)
        while True:
            tid = int(self.uht_tok_id[slot])
            if tid == 0xFFFFFFFF:
                return None
            if int(self.uht_hashes[slot]) == h:
                a = int(self.norm_offsets[tid])
                b = int(self.norm_offsets[tid + 1])
                if b - a == sub_len and self.norm_bytes[a:b] == sub:
                    return tid, float(self.uht_score[slot])
            slot = (slot + 1) & self.ht_mask

    def encode_unigram(self, text: str) -> list[int]:
        if not text:
            return []
        norm = text.replace(" ", "\u2581").encode("utf-8")
        n = len(norm)
        NEG_INF = np.float32(-1e30)
        best_score = [NEG_INF] * (n + 1)
        best_prev = [-1] * (n + 1)
        best_id = [-1] * (n + 1)
        best_score[0] = np.float32(0.0)
        unk_sc = np.float32(self.unk_score)

        pos = 0
        while pos < n:
            b0 = norm[pos]
            clen = 1 if b0 < 0x80 else (2 if b0 < 0xE0 else (3 if b0 < 0xF0 else 4))
            if pos + clen > n:
                clen = n - pos

            cur_s = best_score[pos]
            if cur_s > np.float32(-1e29):
                has_single = False
                end = pos
                for c_idx in range(self.max_piece_chars):
                    if end >= n:
                        break
                    bc = norm[end]
                    step = 1 if bc < 0x80 else (2 if bc < 0xE0 else (3 if bc < 0xF0 else 4))
                    if end + step > n:
                        step = n - end
                    if (end + step) - pos > self.max_piece_bytes:
                        break
                    end += step
                    hit = self.uht_lookup(norm[pos:end])
                    if hit is not None:
                        tid, sc = hit
                        if c_idx == 0:
                            has_single = True
                        cand = np.float32(cur_s + np.float32(sc))
                        if cand > best_score[end]:
                            best_score[end] = cand
                            best_prev[end] = pos
                            best_id[end] = tid
                if not has_single:
                    end = pos + clen
                    cand = np.float32(cur_s + unk_sc)
                    if cand > best_score[end]:
                        best_score[end] = cand
                        best_prev[end] = pos
                        best_id[end] = 0
            pos += clen

        spans = []
        cur = n
        while cur > 0:
            prev = best_prev[cur]
            spans.append((prev, cur, best_id[cur]))
            cur = prev
        spans.reverse()

        out = []
        for prev, cur, tid in spans:
            if tid == 0:
                for b in norm[prev:cur]:
                    out.append(int(self.byte_to_tok[b]))
            else:
                out.append(tid)
        return out

    def format_chat_prompt(self, user_prompt: str, think: bool = False) -> list[int]:
        if self.is_unigram:
            # Sarashina2.2 chat template: <|user|>{msg}</s><|assistant|>
            return [9] + self.encode_unigram(user_prompt) + [2, 8]
        raise NotImplementedError("Use legacy script for BPE")

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for tid in ids:
            if 0 <= tid < self.vocab_size:
                a = int(self.tok_offsets[tid])
                b = int(self.tok_offsets[tid + 1])
                out.extend(self.tok_bytes[a:b])
        return out.decode("utf-8", errors="replace")

    @staticmethod
    def matvec_q8_f32(wq: np.ndarray, ws: np.ndarray, x: np.ndarray) -> np.ndarray:
        M, K = wq.shape
        nb = K // 32
        wb = wq.reshape(M, nb, 32).astype(np.float32)
        xb = x.reshape(nb, 32).astype(np.float32)
        dots = np.einsum("mnb,nb->mn", wb, xb, optimize=True).astype(np.float32)
        return np.sum(dots * ws, axis=1, dtype=np.float32)

    @staticmethod
    def matvec_q8_q8(wq: np.ndarray, ws: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Simulates FAST_Q8=1 INT8xINT8 activation quantization."""
        M, K = wq.shape
        nb = K // 32
        xb = x.reshape(nb, 32).astype(np.float32)
        amax = np.max(np.abs(xb), axis=1)
        xs = (amax / np.float32(127.0)).astype(np.float32)
        inv = np.where(amax > 0.0, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
        xq = np.clip(np.rint(xb * inv[:, None]), -127, 127).astype(np.int32)
        wb = wq.reshape(M, nb, 32).astype(np.int32)
        dots = np.einsum("mnb,nb->mn", wb, xq, optimize=True).astype(np.float32)
        return np.sum(dots * (ws * xs[None, :]), axis=1, dtype=np.float32)

    @staticmethod
    def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
        inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
        return (x * inv * w).astype(np.float32)

    @staticmethod
    def silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        ax = np.abs(gate)
        e = np.exp(-ax).astype(np.float32)
        num = np.where(gate < 0, e, np.float32(1.0))
        silu = (gate * num) / (np.float32(1.0) + e)
        return (silu * up).astype(np.float32)

    def forward_token(self, token_id: int, pos: int, k_cache: np.ndarray, v_cache: np.ndarray,
                      compute_logits: bool = True, fast_q8: bool = True):
        mv = self.matvec_q8_q8 if fast_q8 else self.matvec_q8_f32
        x = (
            self.emb_q[token_id].reshape(-1, 32).astype(np.float32)
            * self.emb_s[token_id][:, None]
        ).reshape(-1)

        half = self.head_dim // 2
        freqs = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim))
        angles = pos * freqs
        cos_v = np.cos(angles).astype(np.float32)[None, :]
        sin_v = np.sin(angles).astype(np.float32)[None, :]
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        gqa_group = self.n_heads // self.n_kv_heads

        for l in range(self.n_layers):
            L = self.layers[l]
            h = self.rmsnorm(x, L["in_norm"], self.rms_norm_eps)
            q = mv(*L["q_proj"], h).reshape(self.n_heads, self.head_dim)
            k = mv(*L["k_proj"], h).reshape(self.n_kv_heads, self.head_dim)
            v = mv(*L["v_proj"], h).reshape(self.n_kv_heads, self.head_dim)

            if self.has_qk_norm:
                q = self.rmsnorm(q, L["q_norm"], self.rms_norm_eps)
                k = self.rmsnorm(k, L["k_norm"], self.rms_norm_eps)

            q1, q2 = q[:, :half], q[:, half:]
            q = np.concatenate([q1 * cos_v - q2 * sin_v, q2 * cos_v + q1 * sin_v], axis=-1)
            k1, k2 = k[:, :half], k[:, half:]
            k = np.concatenate([k1 * cos_v - k2 * sin_v, k2 * cos_v + k1 * sin_v], axis=-1)

            k_cache[l, pos] = k
            v_cache[l, pos] = v

            att_out = np.zeros((self.n_heads, self.head_dim), dtype=np.float32)
            for head in range(self.n_heads):
                kv_h = head // gqa_group
                scores = (k_cache[l, : pos + 1, kv_h] @ q[head]) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores).astype(np.float32)
                probs = probs / np.sum(probs, dtype=np.float32)
                att_out[head] = probs @ v_cache[l, : pos + 1, kv_h]

            x = x + mv(*L["o_proj"], att_out.reshape(-1))

            h2 = self.rmsnorm(x, L["post_norm"], self.rms_norm_eps)
            gate = mv(*L["gate_proj"], h2)
            up = mv(*L["up_proj"], h2)
            act = self.silu_mul(gate, up)
            x = x + mv(*L["down_proj"], act)

        if not compute_logits:
            return None
        x = self.rmsnorm(x, self.final_norm, self.rms_norm_eps)
        return mv(self.lm_head_q, self.lm_head_s, x)

    def generate_greedy(self, prompt_ids: list[int], max_new_tokens: int = 32, fast_q8: bool = True):
        max_len = len(prompt_ids) + max_new_tokens + 4
        k_cache = np.zeros((self.n_layers, max_len, self.n_kv_heads, self.head_dim), dtype=np.float32)
        v_cache = np.zeros((self.n_layers, max_len, self.n_kv_heads, self.head_dim), dtype=np.float32)

        prefill_logits = None
        for pos, tid in enumerate(prompt_ids):
            is_last = pos == len(prompt_ids) - 1
            lg = self.forward_token(tid, pos, k_cache, v_cache, compute_logits=is_last, fast_q8=fast_q8)
            if is_last:
                prefill_logits = lg

        gen = []
        next_tok = int(np.argmax(prefill_logits))
        for step in range(max_new_tokens):
            if next_tok in (self.eos_1, self.eos_2):
                break
            gen.append(next_tok)
            if step == max_new_tokens - 1:
                break
            lg = self.forward_token(next_tok, len(prompt_ids) + step, k_cache, v_cache, compute_logits=True, fast_q8=fast_q8)
            next_tok = int(np.argmax(lg))
        return prefill_logits, gen


def check_conversion(asmbin_path: str, model_dir: str, prompts: list[str], max_tokens: int):
    from export_weights import SafetensorsReader
    import sentencepiece as spm

    print("=== 1. Header & Weight Quantization Fidelity Check ===")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = AsmBinModel(asmbin_path)
    assert model.file_size == os.path.getsize(asmbin_path), "file_size mismatch"
    assert model.dim == cfg["hidden_size"]
    assert model.hidden_dim == cfg["intermediate_size"]
    assert model.n_layers == cfg["num_hidden_layers"]
    assert model.n_heads == cfg["num_attention_heads"]
    assert model.n_kv_heads == cfg["num_key_value_heads"]
    assert model.head_dim == cfg["head_dim"]
    assert model.vocab_size == cfg["vocab_size"]
    assert abs(model.rms_norm_eps - cfg["rms_norm_eps"]) < 1e-10
    assert abs(model.rope_theta - cfg["rope_theta"]) < 1e-2
    assert model.tied_emb == cfg["tie_word_embeddings"]
    assert not model.has_qk_norm
    assert model.is_unigram
    print(f"Header OK: v{model.version}, flags=0x{model.flags:x}, size={model.file_size:,} B ({model.file_size/(1024**2):.2f} MiB)")

    reader = SafetensorsReader(model_dir)
    check_specs = [
        ("model.embed_tokens.weight", lambda: model.dequant_matrix(model.emb_q, model.emb_s)),
        ("model.layers.0.input_layernorm.weight", lambda: model.layers[0]["in_norm"]),
        ("model.layers.0.self_attn.q_proj.weight", lambda: model.dequant_matrix(*model.layers[0]["q_proj"])),
        ("model.layers.0.self_attn.k_proj.weight", lambda: model.dequant_matrix(*model.layers[0]["k_proj"])),
        ("model.layers.0.self_attn.o_proj.weight", lambda: model.dequant_matrix(*model.layers[0]["o_proj"])),
        ("model.layers.0.mlp.gate_proj.weight", lambda: model.dequant_matrix(*model.layers[0]["gate_proj"])),
        ("model.layers.0.mlp.down_proj.weight", lambda: model.dequant_matrix(*model.layers[0]["down_proj"])),
        (f"model.layers.{model.n_layers-1}.mlp.down_proj.weight", lambda: model.dequant_matrix(*model.layers[-1]["down_proj"])),
        ("model.norm.weight", lambda: model.final_norm),
        ("lm_head.weight", lambda: model.dequant_matrix(model.lm_head_q, model.lm_head_s)),
    ]
    for name, getter in check_specs:
        got = getter()
        ref = reader.read_f32(name)
        max_d, mean_d, rmse, cos = metrics(got, ref)
        print(f"  {name:48s} max_err={max_d:.6f} rmse={rmse:.6f} cos={cos:.7f}")
        assert cos > 0.9999, f"Low cosine similarity on {name}: {cos}"
        del got, ref

    print("\n=== 2. Binary .asmbin Unigram Tokenizer vs Official SentencePiece ===")
    sp = spm.SentencePieceProcessor()
    sp.Load(os.path.join(model_dir, "tokenizer.model"))
    test_strings = [
        "",
        " ",
        "   ",
        "こんにちは。日本語で答えてください",
        "7×8はいくつですか",
        "7 * 8 = 56",
        "日本の首都はどこですか？",
        "Hello, world! 12345",
        "  leading and  double  spaces ",
        "改行\nタブ\tテスト\r\nWindows",
        "絵文字😀🚀🇯🇵テスト",
        "東京タワーの高さは333メートルです。",
        "吾輩は猫である。名前はまだ無い。",
        "The quick brown fox jumps over the lazy dog. 0123456789 !@#$%^&*()",
        "全角スペース　と半角スペース の混在テスト",
        "①②③④⑤㈱㈲髙﨑鷗外",
        "これは ▁ リテラルテスト",
        "Sarashina2.2-0.5b-instruct-v0.1をx86-64アセンブリで動かします！",
    ]
    for s in test_strings:
        ref_ids = sp.EncodeAsIds(s)
        got_ids = model.encode_unigram(s)
        assert got_ids == ref_ids, f"Token mismatch on {s!r}: got={got_ids}, ref={ref_ids}"
        if s and "\u2581" not in s:
            assert model.decode(got_ids) == s, f"Decode mismatch on {s!r}: got={model.decode(got_ids)!r}"
    print(f"PASS: {len(test_strings)}/{len(test_strings)} test strings matched official SentencePiece 100% identically!")

    print("\n=== 3. Reference Forward Pass (BF16->FP32 vs .asmbin Q8_0 FAST_Q8=1) ===")
    # Load full BF16->FP32 weights into memory (~3.1 GB FP32 -> or do layer-by-layer streaming to keep RAM low!)
    # Layer-by-layer BF16->FP32 forward for last prompt token logits check on prompt[0]:
    for prompt in prompts:
        p_ids = model.format_chat_prompt(prompt)
        t0 = time.time()
        q8_logits, q8_gen = model.generate_greedy(p_ids, max_new_tokens=max_tokens, fast_q8=True)
        dt = time.time() - t0
        print(f"\nPrompt: {prompt!r}")
        print(f"  PROMPT_TOKENS ({len(p_ids)}): {','.join(map(str, p_ids))}")
        print(f"  Q8_0xQ8_0 ({dt:.1f}s) GEN_TOKENS ({len(q8_gen)}): {','.join(map(str, q8_gen))}")
        print(f"  Q8_0xQ8_0 decoded: {model.decode(q8_gen)!r}")
        print(f"  Q8_0xQ8_0 top5   : {np.argsort(q8_logits)[-5:][::-1].tolist()} {[round(float(x), 3) for x in np.sort(q8_logits)[-5:][::-1]]}")

    # Also compare prefill logits on prompt[0] against exact BF16->FP32 from safetensors!
    p0_ids = model.format_chat_prompt(prompts[0])
    q8_logits_p0, _ = model.generate_greedy(p0_ids, max_new_tokens=1, fast_q8=True)
    # Streaming BF16->FP32 forward pass over all prompt tokens at once!
    T = len(p0_ids)
    emb_all = reader.read_f32("model.embed_tokens.weight")
    H = emb_all[p0_ids].copy()  # [T, dim]
    del emb_all
    half = model.head_dim // 2
    freqs = 1.0 / (model.rope_theta ** (np.arange(0, model.head_dim, 2, dtype=np.float64) / model.head_dim))
    pos_idx = np.arange(T, dtype=np.float64)[:, None]
    cos_t = np.cos(pos_idx * freqs[None, :]).astype(np.float32)[:, None, :]  # [T, 1, half]
    sin_t = np.sin(pos_idx * freqs[None, :]).astype(np.float32)[:, None, :]
    scale = np.float32(1.0 / math.sqrt(model.head_dim))
    gqa_group = model.n_heads // model.n_kv_heads
    for l in range(model.n_layers):
        pfx = f"model.layers.{l}"
        in_norm = reader.read_f32(f"{pfx}.input_layernorm.weight")
        h = model.rmsnorm(H, in_norm, model.rms_norm_eps)
        q = (h @ reader.read_f32(f"{pfx}.self_attn.q_proj.weight").T).reshape(T, model.n_heads, model.head_dim)
        k = (h @ reader.read_f32(f"{pfx}.self_attn.k_proj.weight").T).reshape(T, model.n_kv_heads, model.head_dim)
        v = (h @ reader.read_f32(f"{pfx}.self_attn.v_proj.weight").T).reshape(T, model.n_kv_heads, model.head_dim)
        q = np.concatenate([q[:, :, :half] * cos_t - q[:, :, half:] * sin_t, q[:, :, half:] * cos_t + q[:, :, :half] * sin_t], axis=-1)
        k = np.concatenate([k[:, :, :half] * cos_t - k[:, :, half:] * sin_t, k[:, :, half:] * cos_t + k[:, :, :half] * sin_t], axis=-1)
        att_out = np.zeros((T, model.n_heads, model.head_dim), dtype=np.float32)
        for t in range(T):
            for head in range(model.n_heads):
                kv_h = head // gqa_group
                scores = (k[: t + 1, kv_h] @ q[t, head]) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores).astype(np.float32)
                probs /= np.sum(probs, dtype=np.float32)
                att_out[t, head] = probs @ v[: t + 1, kv_h]
        H = H + (att_out.reshape(T, -1) @ reader.read_f32(f"{pfx}.self_attn.o_proj.weight").T)
        post_norm = reader.read_f32(f"{pfx}.post_attention_layernorm.weight")
        h2 = model.rmsnorm(H, post_norm, model.rms_norm_eps)
        gate = h2 @ reader.read_f32(f"{pfx}.mlp.gate_proj.weight").T
        up = h2 @ reader.read_f32(f"{pfx}.mlp.up_proj.weight").T
        act = model.silu_mul(gate, up)
        H = H + (act @ reader.read_f32(f"{pfx}.mlp.down_proj.weight").T)
    final_h = model.rmsnorm(H[-1], reader.read_f32("model.norm.weight"), model.rms_norm_eps)
    bf16_logits = final_h @ reader.read_f32("lm_head.weight").T
    max_d, mean_d, rmse, cos = metrics(q8_logits_p0, bf16_logits)
    print(f"\n[Prefill Logits: .asmbin Q8_0xQ8_0 vs Original BF16->FP32 safetensors on {prompts[0]!r}]")
    print(f"  max_abs_diff     : {max_d:.5f}")
    print(f"  mean_abs_diff    : {mean_d:.5f}")
    print(f"  rmse             : {rmse:.5f}")
    print(f"  cosine_similarity: {cos:.7f}")
    print(f"  top1_match       : {int(np.argmax(q8_logits_p0)) == int(np.argmax(bf16_logits))} (q8={int(np.argmax(q8_logits_p0))}, bf16={int(np.argmax(bf16_logits))})")
    print(f"  bf16 top5        : {np.argsort(bf16_logits)[-5:][::-1].tolist()} {[round(float(x), 3) for x in np.sort(bf16_logits)[-5:][::-1]]}")
    assert cos > 0.995, f"Prefill logits cosine too low: {cos}"

    reader.close()
    model.close()


def main():
    ap = argparse.ArgumentParser(description="Verify .asmbin v3 conversion and reference inference")
    ap.add_argument("--model", "--asmbin", dest="asmbin", default="models/sarashina2.2-0.5b-q8_0.asmbin")
    ap.add_argument("--check-conversion", default=None, help="Path to original BF16 model dir")
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()

    prompts = args.prompt or [
        "こんにちは。日本語で答えてください",
        "7×8はいくつですか",
    ]
    if args.check_conversion:
        check_conversion(args.asmbin, args.check_conversion, prompts, args.max_tokens)
    else:
        model = AsmBinModel(args.asmbin)
        for p in prompts:
            p_ids = model.format_chat_prompt(p)
            lg, gen = model.generate_greedy(p_ids, max_new_tokens=args.max_tokens, fast_q8=True)
            print(f"Prompt: {p!r} -> PROMPT_TOKENS:{','.join(map(str, p_ids))}")
            print(f"GEN_TOKENS:{','.join(map(str, gen))}")
            print(f"Decoded: {model.decode(gen)!r}\n")
        model.close()


if __name__ == "__main__":
    main()
