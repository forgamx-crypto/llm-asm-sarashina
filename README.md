# llm.asm (Sarashina2.2 Edition)

> **English Summary**
>
> This repository packages the **Sarashina2.2 (`0.5B` / `1B`)** port of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) — a bare-metal x86-64 LLM operating system written in 100% pure NASM assembly — together with a localhost-only UTF-8 COM1 serial bridge ([bridge/serial_bridge.py](bridge/serial_bridge.py)).
> - **Shared 26,884 B kernel** (`asm-llm-os.elf`, binary-identical for 0.5B and 1B; transport-independent Spin-then-HLT idle halt added in v1.1.0, dropping idle host CPU from ~100% per vCPU to ~1% with < 1 ms wakeup and zero inference regression).
> - **Sub-0.5s cold boot** on Proxmox KVM (Intel Core i5-10400, 8 cores assigned): **~22.9 tok/s** decode on Sarashina2.2-0.5B (`< 1s` round-trip, natural Japanese) and **~10 tok/s** on Sarashina2.2-1B (measured with 3 VMs running concurrently).
> - **Note on display:** The 80x25 VGA text console displays non-ASCII Japanese characters as `?`; use COM1 serial (`qm terminal` or `bridge/serial_bridge.py`) for UTF-8 Japanese I/O.
> - **License:** Code under MIT License (upstream `llm.asm`, Alexey Fateev); Sarashina2.2 weights under MIT License (SB Intuitions). Prebuilt ISO images are distributed via GitHub Releases (see [release-assets.md](release-assets.md)).

---

## 概要（これは何か）

本パッケージは、Alexey Fateev 氏による純 x86-64 アセンブリ製の LLM 推論エンジンおよびベアメタル OS である **[llm.asm](https://github.com/alesha-pro/llm.asm)**（元コミット `48feccbfd57cb669440f31ff64958d95bb8b848e`）に対し、SB Intuitions の日本語 LLM **Sarashina2.2** への対応を追加した移植一式と、外部から UTF-8 で対話するためのシリアル中継プログラムをまとめた公開用パッケージです。

- **対応モデル**:
  - `sbintuitions/sarashina2.2-0.5b-instruct-v0.1`（重み `810 MiB` / ISO `822 MiB`）
  - `sbintuitions/sarashina2.2-1b-instruct-v0.1`（重み `1,433 MiB` / ISO `1,444 MiB`）
- **共通カーネル**: カーネル ELF（`asm-llm-os.elf`）は **`26,884` B**（v1.1.0 待機時休止対応、旧 v1.0.0 は `25,284` B）で **0.5B / 1B 完全共通（バイナリ一致）** です。`.asmbin` v3 ヘッダから次元・層数・SentencePiece Unigram トークナイザ・独立 `lm_head`・QK-Norm 有無を動的に読み取るため、1B 版は構成値と重みの差し替えのみで動作します。
- **待機時休止（v1.1.0）**: 待機中のビジーループをトランスポート非依存な Spin-then-HLT（COM1 IRQ4 / PS/2 IRQ1 / Local APIC 10ms タイマ保険 / AP Fixed IPI）へ置き換え、ホスト CPU 消費を約 100%/vCPU → 約 1% 前後へ削減しました（起床 1 ms 未満、推論中は `IF=0` 維持のため速度劣化なし、`/irqs` コマンドで統計表示可能）。

---

## 実機計測結果（Proxmox VE / Intel Core i5-10400 / 8コア割り当て）

同じ Proxmox ホスト（Intel Core i5-10400、各 VM へ 8 コア割り当て、KVM `--cpu host`）で計測した実測値です。

| 構成 | decode tok/s | 備考 |
|---|---:|---|
| Qwen3-0.6B（VM 110） | 約49 | 日本語の生成は弱い |
| Sarashina2.2-0.5B（VM 111） | 約22.9 | 日本語の応答は自然、往復1秒未満 |
| Sarashina2.2-1B（VM 112） | 約10 | 3台同時起動中の計測値 |

その他の確定値：
- **カーネルサイズ**: `26,884` B（0.5B / 1B 共通、SHA-256 完全一致、v1.1.0）
- **Sarashina2.2-0.5B**: 重み `810 MiB`（`849,596,032` B）／ ISO `822 MiB`（`861,550,592` B）
- **Sarashina2.2-1B**: 重み `1,433 MiB`（`1,502,566,016` B）／ ISO `1,444 MiB`（`1,514,561,536` B）
- **起動時間**: 各 **0.5 秒未満**

変換精度や QEMU TCG での検証ログを含む詳細な記録は [docs/results.md](docs/results.md) を参照してください。

---

## 使い方の要点

### 1. ISO を仮想マシンの CD-ROM に接続して起動する

ISO ファイル自体は本リポジトリ（git）には含めず、**GitHub Releases の添付ファイル**として配布する想定です。ファイル一覧・サイズ・SHA-256 チェックサムは [release-assets.md](release-assets.md) を参照してください。

OS もモデル重みもすべて RAM 上に展開されて完結するため、**仮想ディスクは不要（0 GB ディスク）**、**NIC も不要（完全オフライン）** で動作します。

#### Proxmox VE の VM 設定値（例）

| 項目 | 0.5B（VM 111 想定） | 1B（VM 112 想定） | 備考 |
|---|---|---|---|
| マシン / BIOS | `--machine pc` / `--bios seabios` | 同左 | UEFI（OVMF）でも起動確認済み、`seabios` 推奨 |
| CPU タイプ | `--cpu host` | 同左 | **物理 CPU が AVX2 + FMA + F16C 対応であること** |
| コア数 | `--cores 8` | 同左 | カーネル上限 `OS_MAX_CPUS = 64` |
| メモリ量 | **`2048` MiB（2 GiB）** | **`3072` MiB（3 GiB）** | 1B の最小動作は `2048` MiB（実使用約 `1.73 GiB`）。余裕を見て `3072` MiB 推奨 |
| バルーニング | `--balloon 0` | 同左 | **必須**（連続物理 RAM を直接確保するため） |
| ストレージ | 仮想ディスクなし（0 GB） | 同左 | CD-ROM（`--ide2 local:iso/<iso>,media=cdrom`、`--boot order=ide2`）のみ |
| ネットワーク | NIC なし（設定しない） | 同左 | 完全オフライン動作 |
| コンソール / シリアル | `--vga std` / `--serial0 socket` | 同左 | 日本語入出力は `serial0` 経由を使用 |

```bash
# 例: Proxmox VE で Sarashina2.2-0.5B (VM 111) を構成して起動する場合
qm set 111 \
  --machine pc \
  --bios seabios \
  --cpu host \
  --cores 8 \
  --memory 2048 \
  --balloon 0 \
  --vga std \
  --serial0 socket \
  --ide2 local:iso/asm-llm-os-sarashina-0.5b-idle.iso,media=cdrom \
  --boot order=ide2

qm start 111
qm terminal 111
```

> [!WARNING]
> **VGA コンソールでは日本語を表示できません**
>
> 80×25 テキスト VGA コンソール（Proxmox Web UI の noVNC 等）は ASCII ベースの表示であり、**非 ASCII の日本語文字は `?` として表示されます**（PS/2 キーボード入力も ASCII のみ）。
> 日本語の質問・応答を行う場合は、必ず **COM1 シリアル（`qm terminal <vmid>`、QEMU の `-nographic`、または下記の `serial_bridge.py`）** を使用してください。

---

### 2. シリアル中継（`bridge/serial_bridge.py`）の役割と使い方

ベアメタル OS 本体（`26,884` B）にはネットワーク機能も HTTP/API サーバも持たせていません。代わりに、OS の外側に **Python 3 標準ライブラリのみ**で動く軽量なシリアル中継プログラム [bridge/serial_bridge.py](bridge/serial_bridge.py) を用意しています。

**主な役割と仕組み:**
- VM の COM1 シリアル（`--serial unix:/var/run/qemu-server/111.serial0` または `--serial tcp:127.0.0.1:13501`）へ接続し、`asm-llm> ` プロンプトに同期。
- ローカルホスト限定の TCP ポート（デフォルト `127.0.0.1:18080`、`0.0.0.0` 等への外部バインドは拒否）で 1 行の UTF-8 テキストを受信。
- 16550A UART の 16 バイト受信 FIFO が溢れないよう **8 バイト単位・2 ms 間隔**で OS へ送出し、OS 側のエコーバックと `[asm-llm-os]` 計測行を分離した上で、モデル応答本文（UTF-8）のみをクライアントへ返却（`--format json` で計測行付き JSON も可）。
- デフォルトで `/halt`, `/quit`, `exit` のシャットダウンコマンドは TCP 側から無効化（`--allow-halt` で許可）。

```bash
# Proxmox ホスト上で VM 111 のシリアルソケットへ接続する場合
python3 bridge/serial_bridge.py \
  --serial unix:/var/run/qemu-server/111.serial0 \
  --listen-host 127.0.0.1 \
  --listen-port 18080

# 別端末（または ssh -L 18080:127.0.0.1:18080 で転送した作業 PC）から送信
printf '日本の首都はどこですか？\n' | nc -N 127.0.0.1 18080
```

**運用上の注意:**
- QEMU の `--serial0 socket` は同時 1 接続のみのため、`serial_bridge.py` を使う際は `qm terminal <vmid>` を閉じてください。
- 1 リクエストの最大長は OS 側の行バッファ（`LINE_BUF_SIZE = 1024`）に合わせて **1,023 バイト（UTF-8）** までです。

---

### 3. ソースからのビルドと重み変換

`src/` には Sarashina2.2 移植済みの全ソースコード、重み変換スクリプト（`src/scripts/export_weights.py`）、ISO 生成スクリプト（`src/scripts/mkiso.sh`）、変換検証スクリプト（`src/scripts/verify_ref.py`）が含まれています。詳細な手順は **[src/BUILD_SARASHINA.md](src/BUILD_SARASHINA.md)** を参照してください。

---

## パッケージ構成

```text
.
├── README.md                  # 本ドキュメント
├── LICENSE                    # MIT License（元プロジェクト llm.asm と同一）
├── THIRD-PARTY-NOTICES.md     # llm.asm（Alexey Fateev）および Sarashina2.2（SB Intuitions）の帰属表示
├── release-assets.md          # GitHub Releases 添付用 ISO 一覧・SHA-256・対応 VM 設定
├── docs/
│   └── results.md             # ビルドサイズ・検証項目・実機計測の要約
├── bridge/
│   └── serial_bridge.py       # ローカルホスト限定 UTF-8 TCP <-> COM1 シリアル中継
└── src/                       # Sarashina2.2 移植済み llm.asm ソースツリー
    ├── BUILD_SARASHINA.md     # Sarashina 0.5B / 1B ビルド・重み変換・ISO 生成手順
    ├── Makefile
    ├── 01-qwen3-inference/
    ├── 02-baremetal-os/
    ├── 03-minigpt-train/
    ├── shared/
    ├── scripts/
    └── assets/
```

---

## ライセンスとクレジット

- **ソースコード（`src/`, `bridge/serial_bridge.py`）**: **MIT License**  
  元プロジェクト: [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) — Copyright (c) 2026 Alexey Fateev (alesha-pro)（[LICENSE](LICENSE)）
- **Sarashina2.2 モデル重み**: **MIT License**  
  提供元: SB Intuitions（`sbintuitions/sarashina2.2-0.5b-instruct-v0.1` / `sbintuitions/sarashina2.2-1b-instruct-v0.1`）— Copyright (c) 2025 SB Intuitions

帰属表示およびライセンス全文は [LICENSE](LICENSE) と [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) を参照してください。
