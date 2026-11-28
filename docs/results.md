# 検証・実機計測結果の要約

実施日: 2026-11-27  
対象: `llm.asm` Sarashina2.2（0.5B / 1B）移植版カーネル、ブータブル ISO、およびシリアル中継 `serial_bridge.py`

---

## 1. ビルドサイズとコード差分

元プロジェクト [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)（コミット `48feccbfd57cb669440f31ff64958d95bb8b848e`）からの移植ビルド（`make os FAST_Q8=1`）結果：

| 項目 | 実測値 | 備考 |
|---|---:|---|
| ベアメタル OS カーネル (`build/asm-llm-os.elf`) | **`25,284` B**（24.69 KiB） | 0.5B / 1B 共通、SHA-256 完全一致（`b517cf5956b7c2740d3afde7245a6c05c1c92791f7bc71e21d9841d4f91d87a1`） |
| ELF セクション内訳 | `.text` `0x46ca` B / `.rodata` `0x0adc` B / `.bss` `0x262000` B | ELF 32-bit i386 (Multiboot 1), statically linked, stripped, dynamic section なし |
| Qwen3-0.6B カーネルとのサイズ差 | `+1,032` B（旧 `24,252` B） | 64-bit 中間 ELF `asm-llm-os.elf64` は `25,408` B |
| 純アセンブリ変更量 | **追加 `506` 行** / 削除 `155` 行（純増 `+351` 行） | `constants.inc`, `matmul.asm`, `transformer.asm`, `tokenizer.asm`, `kernel.asm`, `main.asm` の 6 ファイル |
| 無改変ファイル | 0 行変更 | `shared/math.asm` および OS 低レイヤ（`boot.asm`, `drivers.asm`, `runtime.asm`, `smp.asm`） |

主なアセンブリ拡張内容：
- `.asmbin` v3 ヘッダ（`HDR_OFF_LM_HEAD=112`, `HDR_FLAG_UNIGRAM=8`, `HDR_FLAG_QK_NORM=2`）と `g_ctx` 拡張（`CTX_SIZE=448`）
- `matmul.asm` への 32B (`ymm`, 8 float) テールループ追加（`head_dim=80` / `112` 対応）
- `tokenizer.asm` の SentencePiece Unigram Viterbi DP 実装（64-bit FNV-1a + Fibonacci ハッシュ表照合 + `<0xNN>` フォールバック + Sarashina チャットテンプレート `<|user|>...</s><|assistant|>`）
- `transformer.asm` の QK-Norm 分岐および独立 `lm_head` 参照

---

## 2. モデル重み変換と数値・トークナイザ検証

`src/scripts/export_weights.py`（`.asmbin` v3, Q8_0, FP16 ブロックスケール）および `src/scripts/verify_ref.py --check-conversion` による検証結果：

| 項目 | Sarashina2.2-0.5B | Sarashina2.2-1B |
|---|---|---|
| 元モデル（Hugging Face MIT） | `sbintuitions/sarashina2.2-0.5b-instruct-v0.1` | `sbintuitions/sarashina2.2-1b-instruct-v0.1` |
| 主な次元構成 | `dim=1280`, `hidden=4480`, `layers=24`, `16Q/8KV`, `head_dim=80`, `vocab=102400` | `dim=1792`, `hidden=6272`, `layers=24`, `16Q/8KV`, `head_dim=112`, `vocab=102400` |
| 変換前 BF16 safetensors | `1,586,121,792` B（`1,512.64 MiB`） | `2,815,103,168` B（`2,684.69 MiB`） |
| 変換後 `.asmbin` v3 | **`849,596,032` B**（**`810.24 MiB`** / `810 MiB`） | **`1,502,566,016` B**（**`1,432.96 MiB`** / `1,433 MiB`） |
| 圧縮率・変換時間 | BF16 比 `53.56%` / `10.23 s` | BF16 比 `53.38%` / `17.99 s` |
| Unigram ハッシュ表 | `102,126` pieces / `262,144` slots（衝突 0 件） | 同一（`tokenizer.model` SHA-256 完全一致） |
| 逆量子化チェック（主要 10 テンソル） | 全テンソル cosine `> 0.99997` | 全テンソル cosine `>= 0.999980` |
| Unigram トークナイザ vs 公式 SentencePiece | **18/18 テスト文字列で完全一致** | **18/18 テスト文字列で完全一致** |
| BF16→FP32 参照との prefill logits 比較 | `cos = 0.9994799`、top-5 トークン順位完全一致 | `cos = 0.9995725`、top-5 トークン順位完全一致 |
| 実測 Arena (`ctx=2048`) | `241 MiB` | `337 MiB`（総使用メモリ約 `1,773 MiB` ≈ `1.73 GiB`） |

---

## 3. QEMU 隔離環境（TCG）およびシリアル中継の検証項目

ビルド直後の VM 側単体検証は、QEMU 8.2.2 TCG（`-machine pc -cpu max -smp 4 -net none`、KVM 非使用）およびローカルソケットのみで実施し、以下を確認した：

1. **QEMU 起動・日本語応答・参照実装とのトークン完全一致**:
   - 0.5B（`-m 2G`）・1B（`-m 3G` および `-m 2G`）ともに CPU 例外ゼロで起動。
   - 「こんにちは。日本語で答えてください」→ `こんにちは！今日はどうしましたか？`
   - 「7×8はいくつですか」→ `7×8は56です。`
   - 「日本の首都はどこですか？」→ `日本の首都は東京です。...`（0.5B / 1B とも `PROMPT_TOKENS`・`GEN_TOKENS` が Python `.asmbin` Q8_0×Q8_0 参照実装と 1 トークンも違わず一致）。
   - QEMU TCG（ソフトウェアエミュレーション 4 コア）時の速度は 0.5B で prefill `0.63〜0.66 tok/s` / decode `0.46〜0.53 tok/s`、1B で prefill `0.18〜0.19 tok/s` / decode `0.13〜0.14 tok/s`。
2. **ISO 単体起動確認**:
   - `asm-llm-os-sarashina.iso`（0.5B：`861,548,544` B / `821.64 MiB`）：SeaBIOS（`-m 2G`）での対話 REPL 日本語応答・`/halt` 正常終了（exit 0）、および UEFI（OVMF `-m 2G`）での起動・`/halt` 正常終了を確認。
   - `asm-llm-os-sarashina-1b.iso`（1B：`1,514,559,488` B / `1,444.40 MiB`）：SeaBIOS（`-m 3G`）での対話 REPL 日本語応答・`/halt` 正常終了、および SeaBIOS（`-m 2G`）での起動・`/halt` 正常終了（`ram_2gb=ok`）を確認。
3. **シリアル中継（`bridge/serial_bridge.py`）試験**:
   - Qwen3-0.6B ISO に対する QEMU 隔離試験にて、英語往復および日本語 UTF-8 往復（`ja_roundtrip=ok`, `echo_exact=True`, `utf8_clean=True`, `[asm-llm-os]` 行分離）を確認。
   - `--serial unix:...` モードのモックソケット動作、および `--listen-host 0.0.0.0` 拒否（終了コード 2）を確認。

---

## 4. 実機計測の条件と結果（Proxmox VE / KVM）

実機環境（Proxmox VE、ホスト CPU **Intel Core i5-10400**、各 VM へ **8 コア割り当て**）での実測値：

| 構成 | decode tok/s | 備考 |
|---|---:|---|
| Qwen3-0.6B（VM 110） | 約49 | 日本語の生成は弱い |
| Sarashina2.2-0.5B（VM 111） | 約22.9 | 日本語の応答は自然、往復1秒未満 |
| Sarashina2.2-1B（VM 112） | 約10 | 3台同時起動中の計測値 |

- 起動時間は各構成とも **0.5 秒未満**。

---

## 5. 既知の制約・留意点

- **VGA テキスト画面の日本語表示**: `02-baremetal-os/drivers.asm` の VGA 80×25 テキストモードは ASCII 表示のため、日本語（非 ASCII 文字）は `?` として出力される。日本語の入出力には COM1 シリアル（`qm terminal`、`-nographic`、`serial_bridge.py`）を使用する必要がある。
- **シリアル行長上限**: OS 側 `LINE_BUF_SIZE = 1024` のため、1 行あたり UTF-8 で **1,023 バイト**まで（`serial_bridge.py` でも超過入力を拒否）。
- **メモリ空間上限**: ブートローダおよび恒等ページマッピングは `0..4 GiB`（利用可能物理上限 `0xF0000000` = `3.75 GiB`）を前提としている。
- **未実装オプション・最適化余地**: モデル推奨パラメータの `repetition_penalty=1.05` は未実装（greedy および `temp`/`topp` サンプリングに対応）。また `dim=1280` / `hidden=4480` の行ストライドは 64B 非倍数であり、`vmovdqu` により正確性は保たれるものの行末パディングによる帯域最適化の余地がある。

---

## 6. v1.1.0 待機時休止（Spin-then-HLT）の移植と実機検証（2026-11-28）

`02-baremetal-os/` の 5 ファイル（`boot.asm`, `drivers.asm`, `kernel.asm`, `os_constants.inc`, `smp.asm`）および `scripts/mkiso.sh` にトランスポート非依存な待機時休止（段階 1：Spin-then-HLT）を実装した。

- **共通カーネル ELF**: `26,884` B（0.5B / 1B 完全共通、`cc7f0164c713e44cd3221489f8168096eff457253e3c4203f2e019d911484b3e`）
- **構成要素**:
  - IDT を 32 → 256 エントリへ拡張し、8259A PIC を `0x20..0x2F` へリマップ（IRQ7 / IRQ15 / LAPIC spurious ガード付き）
  - `console_readline` にて COM1 UART (IRQ4) / PS/2 キーボード (IRQ1) / Local APIC 10 ms ワンショットタイマ保険によるレースフリーな `sti; hlt` 待機
  - SMP AP ワーカーの Dekker フェンス付き Spin-then-HLT と Fixed IPI (`0x40`) 起床、`threads=N` 時の余剰 AP 永久 HLT 待機
  - 推論中は `IF=0` および全割り込み・タイマ停止を維持（推論スループット劣化ゼロ）
  - ブートバナーへの `Idle  :` 行および `/irqs` 診断コマンドの追加
- **待機時ホスト CPU 実測**:
  - QEMU 8.2.2 TCG（4 vCPU）: ベース `333.29%` → 0.5B `1.00%` / 1B `0.33%`（起床 `0.4〜0.9 ms`）
  - Proxmox KVM 実機（VM 111 / VM 112, 8 コア割り当て）: 待機時ホスト CPU **`0.0%〜1.0%`**、日本語質疑・`/bench`（0.5B decode `46.40 tok/s` / 1B decode `25.20 tok/s`）とも正常動作を確認
