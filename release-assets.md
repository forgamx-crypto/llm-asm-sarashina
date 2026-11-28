# Release Assets（GitHub Releases 添付用 ISO 一覧）

ISO ファイル自体はサイズが 600 MiB〜1.5 GiB に及ぶため git リポジトリには含めず、**GitHub Releases** のアセットとして添付する想定です。

---

## 1. 配布対象 ISO 一覧

| モデル | ファイル名 | サイズ（バイト / 表示） | SHA-256 | 対応 VM（実機構成） |
|---|---|---|---|---|
| **Sarashina2.2-0.5B（v1.1.0 休止対応）** | `asm-llm-os-sarashina-0.5b-idle.iso` | `861,550,592` B（`821.64 MiB` / `822 MiB`） | `5a2b50ab37a1d9c005459b48e2e95ab2f0f39f417e23d0cd75bdacbd2378889c` | VM 111（Proxmox） |
| **Sarashina2.2-1B（v1.1.0 休止対応）** | `asm-llm-os-sarashina-1b-idle.iso` | `1,514,561,536` B（`1,444.40 MiB` / `1,444 MiB`） | `0de6a41c66c0d2acb5950662c7fc112227f159480cc78da4d108743c7aeb3dcf` | VM 112（Proxmox） |
| *(旧版 v1.0.0)* Sarashina2.2-0.5B | `asm-llm-os-sarashina.iso` | `861,548,544` B（`821.64 MiB` / `822 MiB`） | `3926dd6cb5366ddf158169fca7f2c9c05d93bf2738f9d9820dc67a5f8b9bf19e` | VM 111（Proxmox） |
| *(旧版 v1.0.0)* Sarashina2.2-1B | `asm-llm-os-sarashina-1b.iso` | `1,514,559,488` B（`1,444.40 MiB` / `1,444 MiB`） | `25338daa2a51d832d04684ea521d7a95b5bb847c38b7ec581706498e8670e4d9` | VM 112（Proxmox） |
| *(比較参考)* Qwen3-0.6B | `asm-llm-os.iso` | `655,409,152` B（`625.05 MiB` / `626M`） | `e16c4ddc99a9def2d3849ebc9938fb1ff3491d8c511717d50dcd5af5d3bbd39c` | VM 110（Proxmox） |

すべての ISO は GRUB2 Multiboot 1 ハイブリッド形式（BIOS + UEFI 両対応、ボリューム ID `ISOIMAGE`）で、内部の `/boot/` に以下を同梱しています：
- `/boot/asm-llm-os.elf`（Sarashina 0.5B / 1B 共通 `26,884` B、旧 v1.0.0 は `25,284` B、Qwen3-0.6B は旧 `24,252` B）
- `/boot/model.asmbin`（0.5B: `849,596,032` B / `810.24 MiB`、1B: `1,502,566,016` B / `1,432.96 MiB`、Qwen3-0.6B: `643,469,504` B / `613.66 MiB`）
- `/boot/grub/`（`i386-pc`・`x86_64-efi`・`grub.cfg`）

---

## 2. 各 ISO に対応する Proxmox VM 推奨設定

共通条件：ホスト CPU は **AVX2 + FMA + F16C** 対応であること。仮想ディスクは不要（0 GB）、NIC も設定しない（完全オフライン）。日本語入出力は VGA（noVNC）ではなく COM1 シリアル（`qm terminal <VMID>` または `bridge/serial_bridge.py`）を使用します。

### Sarashina2.2-0.5B（VM 111 / `asm-llm-os-sarashina-0.5b-idle.iso`）
- `--machine pc --bios seabios --cpu host --cores 8`
- `--memory 2048 --balloon 0`（実測内訳：重み `810.24 MiB` + Arena `241 MiB` + OS 約 `3〜24 MiB` ≒ 約 `1.03〜1.05 GiB`）
- `--vga std --serial0 socket --ide2 local:iso/asm-llm-os-sarashina-0.5b-idle.iso,media=cdrom --boot order=ide2`

### Sarashina2.2-1B（VM 112 / `asm-llm-os-sarashina-1b-idle.iso`）
- `--machine pc --bios seabios --cpu host --cores 8`
- `--memory 3072 --balloon 0`（`ctx=2048` での実測使用量は重み `1,432.96 MiB` + Arena `337 MiB` + OS 約 `3.4 MiB` ≒ 約 `1.73 GiB`。最小 `2048` MiB でも起動確認済みだが、UEFI や `ctx=4096` 余地を考慮し `3072` MiB 推奨）
- `--vga std --serial0 socket --ide2 local:iso/asm-llm-os-sarashina-1b-idle.iso,media=cdrom --boot order=ide2`

### *(参考)* Qwen3-0.6B（VM 110 / `asm-llm-os.iso`）
- `--machine pc --bios seabios --cpu host --cores 8`
- `--memory 2048 --balloon 0`（重み `613.66 MiB` + Arena `449 MiB`）
- `--vga std --serial0 socket --ide2 local:iso/asm-llm-os.iso,media=cdrom --boot order=ide2`

---

## 3. ローカル保管場所の記録（リリースアップロード元）

パッケージ作成元環境における生成済み ISO のファイル名（本 git ツリーには含めない）：
- Sarashina2.2-0.5B（v1.1.0 休止対応）: `asm-llm-os-sarashina-0.5b-idle.iso`
- Sarashina2.2-1B（v1.1.0 休止対応）: `asm-llm-os-sarashina-1b-idle.iso`
- Qwen3-0.6B（比較用）: `asm-llm-os.iso`

ダウンロード後またはアップロード後の照合コマンド：
```bash
sha256sum asm-llm-os-sarashina-0.5b-idle.iso asm-llm-os-sarashina-1b-idle.iso
```
