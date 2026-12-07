# AMD Multi-GPU Launch Presets (`v0.1.0-alpha`)

Ready-to-use launcher scripts bundling the verified **Wave 4.11b Part 3** opt-in environment (`STRATA_*`) so AMD users can launch without manually configuring 200+ variables.

| Preset | Platform | Config Focus | Reference Performance (`Qwen4-35B-A3B-Heretic`, `gfx906` + `gfx1030`) |
|---|---|---|---|
| [`amd-hetero-dflash2-64k.ps1`](amd-hetero-dflash2-64k.ps1) | Windows PowerShell 5.1+ | Peak throughput (`64k_envi` vocab, Stage-0 DFlash2 split-pipe) | **`177.97 avg / 178.22 best tok/s`** (`tech`), `157.77` 4-prompt mean (`4/4` token-exact) |
| [`amd-hetero-dflash2-72k-code.ps1`](amd-hetero-dflash2-72k-code.ps1) | Windows PowerShell 5.1+ | Highest balanced mean + coding (`72k_code_envi` vocab) | **`157.88 avg / 158.35 best tok/s`** 4-prompt mean (`code`: `163.79 / 163.98`) |
| [`amd-hetero-dflash2.sh`](amd-hetero-dflash2.sh) | Linux Bash (ROCm) | Equivalent Stage-0 DFlash2 split-pipe environment | Same verified Wave 4.11b Part 3 env vars (`CUT=22`, `DRY_RUN=1` preview) |
| [`amd-specpipe-mtp.ps1`](amd-specpipe-mtp.ps1) | Windows PowerShell 5.1+ | Simpler `--spec-pipe` setup with MTP (`iq4_nl`) | Uses built-in `--spec-pipe` defaults + `STRATA_PRIMARY_DEVICE` |

---

## Examples

### 1. Preview command without launching (`-DryRun`)

```powershell
.\presets\amd-hetero-dflash2-64k.ps1 -DryRun
.\presets\amd-hetero-dflash2-72k-code.ps1 -DryRun
.\presets\amd-specpipe-mtp.ps1 -DryRun
```

### 2. Launch on Windows 11 (`CUDA1` RDNA2 Stage 0 + `CUDA0` Vega20 Stage 1)

```powershell
.\presets\amd-hetero-dflash2-64k.ps1 `
  -StrataExe "D:\strata\strata.exe" `
  -PackDir "D:\models\pack-trunk40" `
  -NativeGguf "D:\models\qwen4-heretic-trunk40.gguf" `
  -PleGguf "D:\models\Qwen4-35B-A3B-Heretic-Q4_K_M.gguf" `
  -ExpertProfile "D:\models\expert-profile.bin" `
  -DraftModel "D:\models\qwen4-dflash2-q4_0.df2p" `
  -DraftVocab "D:\models\draft_vocab_64k_envi.bin" `
  -RocblasLibrary "D:\hip57\rocblas\library" `
  -Cut 22 -PrimaryDevice 1 -SplitDevice 0
```

### 3. Swapping GPU Ordinals (`-PrimaryDevice` / `-SplitDevice` / `-HipVisibleDevices`)

HIP device indices depend on PCIe slot order on your motherboard:
- Check `strata.exe --help` / startup log (`GPU 0: ...`, `GPU 1: ...`) to verify which ordinal is your faster Wave32 card (`gfx1030`) vs your Stage-1 card (`gfx906`).
- If your RDNA2 card is `GPU 0` and Vega20/MI50 is `GPU 1`, pass `-PrimaryDevice 0 -SplitDevice 1` (or pass `-Cut 17` if keeping Vega20 on Stage 0 and RDNA2 on Stage 1).
- Append `-ExtraArgs @("--short-read", "256")` or any additional `strata` flags as needed.
