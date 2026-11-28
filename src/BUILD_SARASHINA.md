# Sarashina2.2 (0.5B / 1B) ビルド・重み変換・ISO 作成手順

このディレクトリ（`src/`）は [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) に Sarashina2.2 対応（`.asmbin` v3、SentencePiece Unigram トークナイザ、独立 `lm_head`、オプション QK-Norm、32B テール AVX2 対応）を組み込んだソースツリーです。

ベアメタル OS カーネル（`build/asm-llm-os.elf`、`26,884` B）は **0.5B と 1B で共通**です。

---

## 1. 必要なツール・Python パッケージ

- ビルドツール: `nasm`（2.16 以降確認）、GNU `binutils`（`ld`, `objcopy`, `readelf`）、`make`
- 重み変換用 Python 3: `numpy`、`sentencepiece`（公式モデル取得に `huggingface_hub` / `hf` CLI）
- ブータブル ISO 作成用（任意）: `grub-mkrescue`、`grub-pc-bin`、`grub-efi-amd64-bin`、`xorriso`、`mtools`
- 実行確認用（任意）: `qemu-system-x86_64`（AVX2+FMA+F16C 対応環境）

---

## 2. カーネルのビルド

`src/` 直下で以下を実行します（`FAST_Q8=1` がデフォルト）：

```bash
make os FAST_Q8=1
make os-check
```

成功すると `build/asm-llm-os.elf`（`26,884` B、ELF 32-bit Multiboot 1）が生成されます。

---

## 3. 公式モデルの取得と `.asmbin` v3 への変換

### Sarashina2.2-0.5B の場合

```bash
hf download sbintuitions/sarashina2.2-0.5b-instruct-v0.1 \
  config.json generation_config.json model-00001-of-00001.safetensors \
  model.safetensors.index.json tokenizer.model tokenizer_config.json \
  special_tokens_map.json LICENSE \
  --local-dir models/sarashina2.2-0.5b-bf16

python3 scripts/export_weights.py \
  --model-dir models/sarashina2.2-0.5b-bf16 \
  --out models/sarashina2.2-0.5b-q8_0.asmbin \
  --scale-dtype fp16 \
  --max-seq-len 4096
```

### Sarashina2.2-1B の場合

```bash
hf download sbintuitions/sarashina2.2-1b-instruct-v0.1 \
  --local-dir models/sarashina2.2-1b-bf16

python3 scripts/export_weights.py \
  --model-dir models/sarashina2.2-1b-bf16 \
  --out models/sarashina2.2-1b-q8_0.asmbin \
  --scale-dtype fp16 \
  --max-seq-len 4096
```

### 変換正当性の検証（任意）

```bash
python3 scripts/verify_ref.py \
  --model models/sarashina2.2-0.5b-q8_0.asmbin \
  --check-conversion models/sarashina2.2-0.5b-bf16 \
  --max-tokens 24
```

---

## 4. ブータブル ISO の生成（`scripts/mkiso.sh`）

カーネル `build/asm-llm-os.elf` と変換済み重み `.asmbin` をまとめて BIOS + UEFI ハイブリッド ISO を生成します：

```bash
# 0.5B 版 ISO
bash scripts/mkiso.sh \
  build/asm-llm-os.elf \
  models/sarashina2.2-0.5b-q8_0.asmbin \
  build/asm-llm-os-sarashina.iso

# 1B 版 ISO
bash scripts/mkiso.sh \
  build/asm-llm-os.elf \
  models/sarashina2.2-1b-q8_0.asmbin \
  build/asm-llm-os-sarashina-1b.iso
```

*(補足: `scripts/mkiso.sh` は入力の `.asmbin` ファイル名から `Sarashina2.2-0.5B` / `Sarashina2.2-1B` を判別し、`grub.cfg` の `menuentry` 表記を自動で設定します。)*

---

## 5. QEMU での動作確認例

```bash
# KVM 有効ホストでの ISO 起動（0.5B は -m 2G、1B は -m 3G 推奨）
qemu-system-x86_64 -enable-kvm -machine pc -cpu host -m 2G -smp 4 -net none \
  -cdrom build/asm-llm-os-sarashina.iso -boot d -nographic
```
