# AMD Multi-GPU & Single-GPU Launch Presets (`v0.1.0-alpha`)

Ready-to-use launcher scripts bundling the verified **Strata-SpecPipe `v0.1.0-alpha`** environment (`STRATA_*`) so AMD users can launch without manually configuring 100–200+ variables.

> **Important (Windows 11 + Storage)**: Always place GGUF shards, `pack/`, `--ple-gguf`, and draft models on an **NVMe SSD**. Streaming PLE / expert weights from mechanical HDD stalls decode throughput dramatically.

---

## Dual-GPU Non-P2P Split-Pipeline (`Qwen4-35B-A3B-Heretic Q4_K_M`)

| Preset | Platform | Config Focus | Reference Performance (`gfx906` + `gfx1030`, `384/384 MATCH`) |
|---|---|---|---|
| [`amd-hetero-dflash2-64k.ps1`](amd-hetero-dflash2-64k.ps1) | Windows PowerShell 5.1+ | Peak speed (`64k_envi` vocab, `K=22` Stage-0 DFlash2) | **130 W cap**: `177.97 / 178.22 tok/s` (`tech`)<br>**Stock 190 W**: **`181.79 / 182.15 tok/s`** (`tech`) |
| [`amd-hetero-dflash2-72k-code.ps1`](amd-hetero-dflash2-72k-code.ps1) | Windows PowerShell 5.1+ | Balanced 4-prompt + coding (`72k_code_envi` vocab) | **130 W cap**: `157.88` 4-prompt mean (`code`: `163.79`)<br>**Stock 190 W**: **`161.37` 4-prompt mean** (`tech`: `180.20`, `code`: `168.32`) |
| [`amd-hetero-dflash2.sh`](amd-hetero-dflash2.sh) | Linux Bash (ROCm) | Equivalent Stage-0 DFlash2 split-pipe environment | Same verified `STRATA_*` env vars (`CUT=22`, `DRY_RUN=1` preview) |
| [`amd-specpipe-mtp.ps1`](amd-specpipe-mtp.ps1) | Windows PowerShell 5.1+ | Simpler `--spec-pipe` setup with MTP (`iq4_nl`) | Uses built-in `--spec-pipe` defaults + `STRATA_PRIMARY_DEVICE` |

---

## Single-GPU 16 GB VRAM (`unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_S`, NVMe SSD)

All single-GPU presets fit **100% (`10,240 / 10,240`) experts in VRAM** (`0/0` RAM/file blobs during decode):

| Preset | Target GPU | Mode | Verified Throughput (`384/384 MATCH`, `r1 == r2`) |
|---|---|---|---|
| [`amd-single-rx6800-dflash2.ps1`](amd-single-rx6800-dflash2.ps1) | **RX 6800 / 6900 (`gfx1030`, Wave32)** | DFlash2 (`cap=6`, `--df2-head-q4`, `GPU_MAX_HW_QUEUES=8`) | `tech`: **`155.42 / 155.53 tok/s`** (`2.96×` vs Upstream MTP `52.52`)<br>`code`: **`125.69 / 129.14 tok/s`** |
| [`amd-single-rx6800-plain.ps1`](amd-single-rx6800-plain.ps1) | **RX 6800 / 6900 (`gfx1030`, Wave32)** | Plain (`--spec 2`, suffix only) | `tech`: **`90.64 / 91.19 tok/s`** (`+5.1%` vs Upstream `86.26`)<br>`code`: **`83.41 / 83.98 tok/s`** |
| [`amd-single-mi50-dflash2.ps1`](amd-single-mi50-dflash2.ps1) | **MI50 / Radeon Pro VII (`gfx906`, Wave64)** | DFlash2 (`-Mode dflash2`, default) or Plain (`-Mode plain`) | **130 W cap**: `110.89` (`tech`) / `95.41` (`code`)<br>**Stock 190 W**: **`132.62`** (`tech`, peak `133.63`) / **`110.88`** (`code`) |

---

## Examples

### 1. Preview any command without launching (`-DryRun`)

```powershell
.\presets\amd-hetero-dflash2-64k.ps1 -DryRun
.\presets\amd-hetero-dflash2-72k-code.ps1 -DryRun
.\presets\amd-specpipe-mtp.ps1 -DryRun
.\presets\amd-single-rx6800-dflash2.ps1 -DryRun
.\presets\amd-single-rx6800-plain.ps1 -DryRun
.\presets\amd-single-mi50-dflash2.ps1 -DryRun
.\presets\amd-single-mi50-dflash2.ps1 -Mode plain -DryRun
```

### 2. Launch Single-GPU RX 6800 DFlash2 on Windows 11

> Note: Single-GPU DFlash2 requires `GPU_MAX_HW_QUEUES=8` on Windows HIP 5.7 (automatically set both inside `strata.exe` when `!has_layer_split && has_dflash2` and inside [`amd-single-rx6800-dflash2.ps1`](amd-single-rx6800-dflash2.ps1)). Do **not** set `GPU_MAX_HW_QUEUES=8` on Dual-GPU `--layer-split` runs.

```powershell
.\presets\amd-single-rx6800-dflash2.ps1 `
  -StrataExe "D:\strata\strata.exe" `
  -PackDir "D:\models\qwen4-ud-iq2s\pack" `
  -NativeGguf "D:\models\qwen4-ud-iq2s\trunk40.gguf" `
  -PleGguf "D:\models\qwen4-ud-iq2s\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" `
  -ExpertProfile "D:\models\qwen4-ud-iq2s\expert-profile-40x256.bin" `
  -DraftModel "D:\models\qwen4-dflash2-q4_0.df2p" `
  -DraftVocab "D:\models\draft_vocab_64k_envi.bin" `
  -RocblasLibrary "D:\strata\rocblas\library" `
  -HipVisibleDevices "0"
```

### 3. Swapping GPU Ordinals on Multi-GPU Rigs (`-PrimaryDevice` / `-SplitDevice`)

HIP device indices follow PCIe bus order on your motherboard:
- Check `strata.exe --help` / startup log (`GPU 0: ...`, `GPU 1: ...`) to verify which ordinal is Wave32 RDNA2 (`gfx1030`) vs Vega20 (`gfx906`).
- If your RDNA2 card is `GPU 0` and Vega20/MI50 is `GPU 1`, pass `-PrimaryDevice 0 -SplitDevice 1` on Dual-GPU presets (or adjust `-Cut` if reversing stage placement).
- Append `-ExtraArgs @("--short-read", "256")` or any additional `strata` flags as needed.
