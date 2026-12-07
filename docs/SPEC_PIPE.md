# SpecPipe — Overlapped Speculative Pipeline (`--spec-pipe`)

**SpecPipe** is an overlapped 2-GPU speculative decoding pipeline built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) (see [PR #8124](https://github.com/Niko1221/Strata/pull/8124) and [MULTI_GPU.md](MULTI_GPU.md)).

It is explicitly named and surfaced as **`--spec-pipe`** to distinguish it from traditional **Sequential Layer Split** (`--layer-split K` with `--pipeline-windows 0`) and upstream's **Host-Synced Speculative Pipeline** (`--pipeline-windows 2` without 2-parity hand-off overlap or async Stage-1).

---

## Three Multi-GPU Execution Regimes

| Regime | Flag | Scheduling behavior | Measured Avg TG (2-GPU non-P2P) |
|---|---|---|---|
| **Sequential Layer Split** | `--layer-split K --pipeline-windows 0` | Stage 1 waits until Stage 0 completes a token/window | `66.23 t/s` (`K=20`) |
| **Host-Synced Speculative Pipeline** | `--layer-split K --pipeline-windows 2` | Two parities alternate, but Stage 1 waits for Stage 0 host completion between stages | `87.6–87.9 t/s` (`K=18`) |
| **SpecPipe** *(Overlapped Speculative Pipeline)* | `--spec-pipe K` | 2-parity overlapped Stage-0 → Stage-1 GPU hand-off, dedicated Stage-1 worker thread, host-flag poll short-circuit, warm-graph PLE gather overlap, high-priority stage streams, Stage-0 MTP (`mtp_first`), auto non-P2P bounce, lazy chain + lookup run + `hit_min=0.30` | **`94.35–95.40 t/s`** (`95.10 t/s` clean peak, `K=17`) |
| **SpecPipe + DFlash2 + Repacked Wave64/Wave32 HIP Kernels** *(Wave 4.10 token-exact, opt-in)* | `--layer-split 22 --pipeline-windows 2 --draft dflash2` + `STRATA_PRIMARY_DEVICE=1` | Stage-0 DFlash2 split-pipeline (`Q4_0`/`Q4_K` repacked, `CTX_FUSE`, `HEAD_REPACK_V2`, `ATTN_V2`), OSP bonus-undo skip & prefix branching, repacked MoE expert caches (`W64` / `W32` + `NT` + `SH9_EXACT`), Wave64 `Q6_K` dense/head repack + fused argmax, fused router v3, QSA attn v3, GDN commit batch | **`167.40 avg / 170.40 best tok/s`** (`96k_envi`, `384/384 MATCH`) |
| **SpecPipe + DFlash2 + GDN v3 + Write-Through Taps** *(Wave 4.11b Part 3 token-exact, opt-in)* | `--layer-split 22 --pipeline-windows 2 --draft dflash2` + `STRATA_PRIMARY_DEVICE=1` | Wave 4.10 stack + `GDN_STEP_V3_W64/W32`, `DF2_ATTN_V5_F16KV`, `DF2_TAP_WT`, `DF2_LOWP_CAP2`, `draft_conf=0.30` with compact EN/VI/Code vocabs (`64k_envi` & `72k_code_envi`); launch presets in [`presets/`](../presets/README.md) | **`177.97 avg / 178.22 best tok/s`** (`64k_envi` `tech`; 4-prompt mean `157.88` on `72k_code_envi`, `4/4` `384/384 MATCH`) |

*(Measured on Windows 11 with a non-P2P AMD Radeon Pro VII `gfx906` @ 130 W SPPT cap + AMD Radeon RX 6800 `gfx1030` rig running Qwen4-35B-A3B-Heretic `Q4_K_M` (`pack-trunk40`, `q4_lite`) at 131K `--kv int8` on a local heterogeneous COv5 HIP 5.7 build; raw logs in [`benchmarks/v0.1.0-alpha/`](../benchmarks/v0.1.0-alpha/README.md). Earlier MTP baseline ran `--spec 2 --spec-min-p 0.50`; Wave 4.10 ran DFlash2 `--spec 8 --draft-conf 0.25 --spec-min-p 0.10 --suffix-draft 4` on `96k_envi` (`tech 165.98 / 168.59`, `code 158.69 / 161.94`, `long 138.07 / 140.38`; separate vocab A/B `latin62k 169.84 / 174.01`, `en40k 170.08 / 173.11`). Wave 4.11b Part 3 ran `--spec 8 --draft-conf 0.30 --spec-min-p 0.10 --suffix-draft 4` with `4/4` greedy `384/384` token-exact parity (`MATCH` + `r1 == r2`, alongside `0-diff` bit-exact kernel unit self-tests): `64k_envi` `tech 177.97 / 178.22`, `code 160.55 / 163.22`, `long 145.05 / 145.33`, `viet 147.52 / 148.26` (mean `157.77 / 158.76`); `72k_code_envi` `tech 175.41 / 176.36`, `code 163.79 / 163.98`, `long 145.70 / 145.93`, `viet 146.62 / 147.14` (mean `157.88 / 158.35`). Note that 4-prompt greedy token-exact parity is not a formal proof of full-pipeline bitwise FP identity across arbitrary prompts/architectures. Default non-OSP `--pipeline-windows 0` with opt-in flags off scores `98.20 tok/s` (`STRATA_SPLIT_OVERLAP=0`) and `101.77 tok/s` (`STRATA_SPLIT_OVERLAP=1`), both `384/384 MATCH`.)*

---

## Quick Usage

Instead of passing `--layer-split 17 --pipeline-windows 2` plus six environment switches, pass `--spec-pipe`:

```bash
strata --serve ... \
  --spec-pipe 17 \
  --mtp /path/to/mtp --spec 2 --spec-min-p 0.5
```

`--spec-pipe <K|auto>` keeps every existing default path completely untouched when omitted, and individual environment variables / flags still override any component when set explicitly:

| Setting implied by `--spec-pipe` | Equivalent default | Purpose |
|---|---|---|
| `--layer-split <K\|auto>` | — | Layer split cut between Stage 0 and Stage 1 |
| `--pipeline-windows 2` | `--pipeline-windows 2` | Dual even/odd verifier pipeline across prompt short reads and decode (`--pipeline-windows 0\|1` overrides) |
| `--spec-pipe <K\|auto>` | Sets the remaining defaults below only when explicitly unset |
| `STRATA_MTP_STAGE0=1` | `1` | Places MTP drafter on Stage 0 (`mtp_first`) so drafting runs on Stage 0 while Stage 1 verifies |
| `STRATA_SPLIT_OVERLAP=1` | `1` | Enables 2-parity GPU-flag hand-off overlap between Stage 0 and Stage 1 |
| `STRATA_PIPELINE_ASYNC_L1=1` | `1` | Runs Stage-1 `pl_commit_async` + next-window `pl_launch` on dedicated worker thread `strata-l1` concurrently with Stage-0 MTP `chain_launch` |
| `STRATA_PIPELINE_HIGH_PRIO=1` | `1` | Requests high-priority GPU streams for pipeline stages where supported (HIP/CUDA; safe fallback on Metal) |
| `STRATA_PIPELINE_LAZY_CHAIN=1` | `1` | Runs MTP chain steps lazily via `chain_extend` |
| `STRATA_PIPELINE_LOOKUP_RUN=1` | `1` | Keeps lookup-matched windows on the lookup continuation run |
| `STRATA_PIPELINE_HIT_MIN=0.30` | `0.30` | Speculative launch threshold based on rolling measured hit share (overridden if `STRATA_PIPELINE_THETA` or `STRATA_PIPELINE_HIT_MIN` is explicitly set) |
| `STRATA_ONE_TOKEN_COMMIT=1` | `1` | Self-commits `T=1` windows; under `--spec-pipe`, Stage 1 (`pl_self_commit_`) skips `commit_exec_` on non-rolling `T=1` windows as well |
| `STRATA_MTP_HIP_PRIO=1` | `1` | Enables high-priority stream creation for the HIP MTP drafter (`hipStreamCreateWithPriority`) |
| `STRATA_HEAD_MIX_MULTI=1` | `1` | Keeps the multi-token hyper-connection head mixer enabled on `--spec-pipe` |
| `STRATA_FUSE_HITS=1` | `1` | Fuses resident hit updates across decode kernels on `--spec-pipe` |
| `STRATA_SNAP_NO_FLUSH=1` | `1` | Skips redundant `cudaStreamQuery(sn.side)` doorbell flushes after side-stream GDN snapshot copies (`STRATA_SNAP_NO_FLUSH=0` restores flush) |

All settings and switches are listed in [SETTINGS.md](SETTINGS.md).

---

## Reversed Split & Asymmetric Wave-Size Heterogeneous HIP Build

SpecPipe includes several optimizations specifically targeting heterogeneous or bandwidth-asymmetric AMD multi-GPU configurations (such as Vega20 `gfx906` wave64 + RDNA2 `gfx1030` wave32):

- **Reversed Device Placement (`STRATA_PRIMARY_DEVICE`)**: `--layer-split` and `--spec-pipe` now honor `STRATA_PRIMARY_DEVICE`. For example, placing a faster wave32 RDNA2 card as Stage 0 (`CUDA1`) and a Vega20 card as Stage 1 (`CUDA0`) at `K=24`:

  ```bash
  STRATA_PRIMARY_DEVICE=1 strata --serve ... \
    --spec-pipe 24 --split-device 0 \
    --mtp /path/to/mtp-rt-iq4nl --mtp-q4 all --spec 2 --spec-min-p 0.5
  ```

- **Heterogeneous COv5 HIP Build (`tools/build_hetero_hip57.cmd`)**: Uses a modern ROCm Clang compiler (`ROCM_CLANG_ROOT`, wave64 for `gfx906` + native wave32 for `gfx1030` in one `-mcode-object-version=5` fatbin) compiled against and linked with the Windows HIP 5.7 SDK (`HIP57_SDK_ROOT`) so `hipDeviceProp_t` ABI and runtime DLLs stay aligned while unlocking `rdna_mmvq`, `rdna_gr`, `qsa_decode_attn`, and `megakernel_gdn` native wave32 paths on `gfx1030`.
- **HIP `STRATA_Q4_OPT` & Bit-Plane LM Head**:
  - `route_and_plan_256x8_{t1,m4,m8}_kernel` and `resident_plan_warp_kernel` in `verify_kernels.cu` now compile on HIP via a warp-shuffle `match_any_warp32` path when building `STRATA_GEOMETRY=q4_lite`.
  - Two-stage bit-plane LM head (`STRATA_VHEAD_BITPLANE=1`) now supports HIP (`gfx906` + wave32 RDNA) via `vhead_stage1_hip_kernel` using `STRATA_DP4A`.
- **MTP `IQ4_NL` Repack (`--mtp-q4 all`)**: Re-quantizing the MTP draft experts to `iq4_nl` trims draft read bandwidth by ~2x on PCIe/HBM cards:

  ```bash
  python terminal/tools/qwen4_mtp_rt.py \
    --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --out  mtp-rt-iq4nl \
    --experts iq4_nl
  ```

---

## How Non-P2P Multi-GPU Works Automatically

When peer access (`cudaDeviceCanAccessPeer`) is available (NVLink or PCIe P2P), SpecPipe uses direct device copies and event waits cleanly. When peer access is **not** available across the split GPUs:

- Mapped hand-off buffers and ready flags resolve `cudaHostGetDevicePointer` under each stage's own device context.
- `NativeEmbed` caches per-device mapped pointers atomically so cross-card lookups use the active GPU's device address.
- Stage-0 MTP (`mtp_first`) automatically enables an async pinned host residual mirror (`Verifier::final_R_host()`) and pinned host bounce transfers without failing or stalling on missing P2P.

---

## Attribution & License

This repository (**`Strata-SpecPipe`**) is an independent research & optimization fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) distributed under the upstream [MIT License](../LICENSE).
