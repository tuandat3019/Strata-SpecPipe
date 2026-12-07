<h1 align="center">Strata-SpecPipe</h1>

<p align="center">
  <b>Overlapped Speculative Pipeline (<code>--spec-pipe</code>), Stage-0 DFlash2 Split-Pipeline &amp; Native Wave64/Wave32 HIP Kernels for Asymmetric &amp; Non-P2P Multi-GPU Inference</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0ab887.svg" alt="MIT License"></a>
  <a href="https://github.com/tuandat3019/Strata-SpecPipe/releases/tag/v0.1.0-alpha"><img src="https://img.shields.io/badge/Release-v0.1.0--alpha-blue.svg" alt="v0.1.0-alpha"></a>
  <a href="https://github.com/tuandat3019/Strata-SpecPipe/pulls"><img src="https://img.shields.io/badge/PRs-welcome-2ea44f.svg" alt="PRs Welcome"></a>
  <a href="https://github.com/tuandat3019/Strata-SpecPipe/issues"><img src="https://img.shields.io/github/issues/tuandat3019/Strata-SpecPipe" alt="Issues"></a>
  <a href="https://github.com/Niko1221/Strata/pull/8124"><img src="https://img.shields.io/badge/Upstream_PR-%238124-0366d6.svg" alt="Upstream PR #8124"></a>
</p>

**Strata-SpecPipe** is an independent multi-GPU inference engine fork built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) under the [MIT License](LICENSE). It focuses on eliminating multi-GPU synchronization bubbles, scaling speculative decoding over PCIe without NVLink/xGMI P2P, and unlocking native **Wave64 (`gfx906`)** + **Wave32 (`gfx1030`)** AMD HIP execution — delivering up to **`177.97 avg / 178.22 best tok/s`** (`2.69×` over upstream sequential layer splits, verified `384/384` greedy token-exact across all 4 benchmark prompts).

> **Prebuilt Preview & Launchers**: See [GitHub Release `v0.1.0-alpha — AMD Performance Preview`](https://github.com/tuandat3019/Strata-SpecPipe/releases/tag/v0.1.0-alpha), ready-to-run [`presets/`](presets/README.md), and raw reproducible logs in [`benchmarks/v0.1.0-alpha/`](benchmarks/v0.1.0-alpha/README.md).

---

## Who This Project Is For

- **Non-P2P & consumer multi-GPU builders** running over PCIe without NVLink or xGMI, where standard sequential layer splits (`--layer-split K --pipeline-windows 0`) stall on host synchronization at every window.
- **Heterogeneous & mixed-generation AMD GPU users**, especially rigs pairing HBM Vega20 (**Radeon Pro VII / Instinct MI50**, `gfx906`, Wave64) with RDNA2 (**RX 6800 / RX 6900**, `gfx1030`, Wave32) on Windows HIP 5.7 or Linux ROCm.
- **Multi-GPU NVIDIA & AMD enthusiasts** looking for N-stage **Overlapped Speculative Pipelining (`--spec-pipe` / `--pipeline-windows 2`)** with strict opt-in isolation so default `--pipeline-windows 0` behavior remains untouched when disabled.
- **Systems & GPU kernel contributors** advancing fast, verifiable local MoE inference on models such as **Qwen4-35B-A3B** with `0` VGPR register spills.

---

## Benchmarks: From Upstream Strata Baseline to Current Peak

### Test Platform & Verification Protocol

- **Hardware**: Windows 11, non-P2P **AMD Radeon Pro VII (`gfx906`, 16 GB HBM2, 130 W SPPT cap) + AMD Radeon RX 6800 (`gfx1030`, 16 GB GDDR6)** (`CUDA1` Stage 0 layers `0..21`, `CUDA0` Stage 1 layers `22..39`)
- **Model**: `Qwen4-35B-A3B-Heretic` (`Q4_K_M`, `pack-trunk40`, `q4_lite`), `131072` max context, `--kv int8`
- **Engine Build**: Heterogeneous COv5 HIP 5.7 binary ([`tools/build_hetero_hip57.cmd`](tools/build_hetero_hip57.cmd))
- **Raw Data & Prompts**: All sanitized JSON summaries and exact tokenized prompts are published in [`benchmarks/v0.1.0-alpha/`](benchmarks/v0.1.0-alpha/README.md) (`1` warmup + `2` measured runs of `384` tokens per arm).

### Verification Precision: Kernel Bit-Exact Self-Tests vs. End-to-End Token-Exact Parity

We distinguish explicitly between **kernel-level bitwise agreement** and **end-to-end token-level greedy parity**:

1. **Kernel Unit Self-Tests (`0-ULP / bit-exact` on tested shapes)**: On startup, optimized kernels are verified bit-for-bit (`0-diff PASS`) against plain reference implementations on tested decode shapes — including `q6k_repack_w64`, `q4k_repack_w64`, `q6k_repack_w64 head+argmax`, `repack[W32_TILED2]`, `repack[W64_TILED4]`, `STRATA_GR_EXACT_V2`, `STRATA_DF2_ATTN_V5_F16KV`, and `STRATA_MMVF_WAVE` (plus `0` VGPR register spills on modified kernels across both `gfx906` and `gfx1030`).
2. **End-to-End Decode Parity (`384/384` greedy token-exact on 4 benchmark prompts)**: Across `tech`, `code`, `long`, and `viet` (`384` greedy tokens each), every promoted Wave 4.11b Part 3 configuration achieves **`384/384 MATCH`** against the `p1` serial reference (`--pipeline-windows 0`) and deterministic **`r1 == r2`** repeatability with `0/0` RAM/file expert blobs and empty `err_lines`/`bad_lines`. Note that greedy token-exact parity across these 4 prompts is **not** a formal proof of full-pipeline bitwise floating-point identity across all arbitrary prompts, sampling settings, or other GPU architectures.

### Performance Progression

| Milestone | Engine / Pipeline Configuration | Avg `tok/s` | Best `tok/s` | Speedup vs Upstream Seq |
|---|---|---|---|---|
| **Upstream Strata — Sequential** | `--layer-split 20 --pipeline-windows 0` (MTP) | `66.23` | — | `1.00×` |
| **Upstream Strata — Host-Synced** | `--layer-split 18 --pipeline-windows 2` (MTP) | `87.6–87.9` | — | `1.32×` |
| **SpecPipe Baseline ([PR #8124](https://github.com/Niko1221/Strata/pull/8124))** | `--spec-pipe 17` (MTP, `AsyncL1`, 2-parity GPU-flag hand-off) | `94.35–95.40` | `95.10` *(clean)* | `1.44×` |
| **Wave P2 — Tuned MTP + HIP** | `--spec-pipe 17`, MTP `iq4_nl` + HIP kernels | `111.16` | `111.75` | `1.68×` |
| **Wave 4.6 — Stage-0 DFlash2** | `K=22`, `STRATA_PRIMARY_DEVICE=1`, DFlash2 `Q4_0` + `Q4_K` head (`96k_envi`) | `125.94` | `128.34` | `1.90×` |
| **Wave 4.8 → 4.9 — OSP + RDNA2 Fix** | Eager fresh launch, prefix branching, RDNA2 expert repack fix (`96k_envi`) | `144.66 → 151.04` | `153.12` | `2.28×` |
| **Wave 4.10 — Wave64/32 Repack** | Repacked MoE/Dense/Head, bonus-undo skip, fused router v3, QSA attn v3 (`96k_envi`) | `167.40` | `170.40` | `2.53×` |
| **Wave 4.11b Part 3 — Balanced Mean** | `K=22`, `72k_code_envi` vocab (`draft_conf=0.30`), `GDN_STEP_V3`, `DF2_ATTN_V5_F16KV`, `DF2_TAP_WT`, `DF2_LOWP_CAP2` | `175.41` *(tech)*<br>`157.88` *(4-prompt mean)* | `176.36` *(tech)*<br>`158.35` *(mean)* | `2.65×` |
| **Wave 4.11b Part 3 — Highest Peak** | `K=22`, `64k_envi` vocab (`draft_conf=0.30`), `GDN_STEP_V3`, `DF2_ATTN_V5_F16KV`, `DF2_TAP_WT`, `DF2_LOWP_CAP2` | **`177.97`** *(tech)*<br>`157.77` *(4-prompt mean)* | **`178.22`** *(tech)*<br>`158.76` *(mean)* | **`2.69×`** *(vs `66.23`)*<br>**`2.03×`** *(vs `--pipeline-windows 2`)* |

> **Default non-OSP isolation (`--pipeline-windows 0`, neutral opt-in flags off)**: `98.20 tok/s` (`STRATA_SPLIT_OVERLAP=0`) and `101.77 tok/s` (`STRATA_SPLIT_OVERLAP=1`), both `384/384 MATCH` and `r1 == r2` ([`nonosp_isolation_neutral.json`](benchmarks/v0.1.0-alpha/nonosp_isolation_neutral.json)).

### Wave 4.11b Part 3 — 4-Prompt Token-Exact Matrix (`K=22`, `384/384 MATCH`, `r1 == r2`)

| Draft Vocabulary | `tech` (avg / best) | `code` (avg / best) | `long` (avg / best) | `viet` (avg / best) | 4-Prompt Mean (avg / best) | Token-Exact |
|---|---|---|---|---|---|---|
| **`64k_envi`** | **`177.97 / 178.22`** *(73.48% acc, 10.96 ms/win)* | `160.55 / 163.22` *(70.63% acc, 10.56 ms/win)* | `145.05 / 145.33` *(68.26% acc, 10.99 ms/win)* | `147.52 / 148.26` *(60.09% acc, 10.61 ms/win)* | `157.77 / 158.76` | `4/4` |
| **`72k_code_envi`** | `175.41 / 176.36` *(71.79% acc, 11.12 ms/win)* | **`163.79 / 163.98`** *(71.62% acc, 10.54 ms/win)* | **`145.70 / 145.93`** *(65.25% acc, 11.05 ms/win)* | `146.62 / 147.14` *(60.44% acc, 10.62 ms/win)* | **`157.88 / 158.35`** | `4/4` |
| **`64k_code_v2`** | `175.69 / 177.80` | `158.29 / 160.31` | `145.54 / 145.87` | `147.61 / 148.73` | `156.78 / 158.18` | `4/4` |

---

## Ready-to-Use AMD Presets (`presets/`)

Skip setting 200+ tuning flags manually — use the ready-made launchers in [`presets/`](presets/README.md) (all support `-DryRun` / `DRY_RUN=1`):

- [`presets/amd-hetero-dflash2-64k.ps1`](presets/amd-hetero-dflash2-64k.ps1) — Windows peak throughput preset (`64k_envi`, `177.97 / 178.22 tok/s` `tech`)
- [`presets/amd-hetero-dflash2-72k-code.ps1`](presets/amd-hetero-dflash2-72k-code.ps1) — Windows highest 4-prompt balanced preset (`72k_code_envi`, `157.88` mean)
- [`presets/amd-hetero-dflash2.sh`](presets/amd-hetero-dflash2.sh) — Linux ROCm equivalent of the Wave 4.11b Part 3 environment
- [`presets/amd-specpipe-mtp.ps1`](presets/amd-specpipe-mtp.ps1) — Simple `--spec-pipe` launcher for MTP setups (`--mtp-q4 all`)

```powershell
# Preview the exact Wave 4.11b Part 3 command line without executing:
.\presets\amd-hetero-dflash2-64k.ps1 -DryRun
```

---

## What Was Built & Optimized

1. **Overlapped Speculative Pipeline (`--spec-pipe` / OSP, [PR #8124](https://github.com/Niko1221/Strata/pull/8124))**
   - **2-Parity GPU-Flag Hand-Off**: Stage `N` writes activations + completion flag via `handoff_publish_vec4` while Stage `N+1` starts without host blocking, generalized to `N` non-cyclic stages.
   - **Concurrent Stage-1 Worker (`AsyncL1`) & High-Priority Streams**: Dedicated `strata-l1` thread commits and launches Stage 1 concurrently with Stage-0 drafting and next-window preparation.
   - **Automatic Non-P2P Bounce**: Detects missing P2P/peer access and uses mapped pinned host memory with per-device pointer caching.
   - **Scheduling & Rollback Cuts**: OSP prefix branching (`STRATA_OSP_PREFIX_BRANCH`), Stage-0 bonus-undo skip (`STRATA_OSP_BONUS_UNDO_SKIP`), eager fresh-window launch (`STRATA_DF2_EAGER_T1`, `STRATA_DF2_EAGER_TX`), adaptive EV2 + `STRATA_DF2_LOWP_CAP2`, plus experimental opt-in multi-root speculative Window B (`STRATA_OSP_ALT_ROOTS=0..3`, off by default, currently under validation).

2. **Stage-0 DFlash2 Split-Pipeline**
   - DFlash2 drafter on Stage 0 (`STRATA_DF2_SPLIT_PIPE=1`) with Stage-1 write-through tap bounce (`STRATA_DF2_TAP_WT`), fused context (`STRATA_DF2_CTX_FUSE`), FP16-KV attention v5 (`STRATA_DF2_ATTN_V5_F16KV`), repacked `Q4_0` weights (`STRATA_DF2_Q4_REPACK`), Wave32 SoA `Q4_K` draft head with fused top-k (`STRATA_DF2_HEAD_REPACK_V2`, `STRATA_DF2_HEAD_FUSED_TOPK`), continuous continuation drafting (`STRATA_DF2_SPLIT_CONT`), and compact EN/VI/Code draft vocabularies.

3. **Heterogeneous COv5 HIP 5.7 Build & Reversed Split**
   - [`tools/build_hetero_hip57.cmd`](tools/build_hetero_hip57.cmd) compiles native Wave64 (`gfx906`) and native Wave32 (`gfx1030`) device code into a single `-mcode-object-version=5` fatbin using ROCm Clang linked against Windows HIP 5.7 SDK (`hipDeviceProp_t` ABI safe).
   - `STRATA_PRIMARY_DEVICE` enables reversed placement (putting the faster Wave32 RDNA2 card on Stage 0 with DFlash2 while Stage 1 runs on HBM Vega20).

4. **Native Wave64 (`gfx906`) & Wave32 (`gfx1030`) Zero-Spill HIP Kernels**
   - **MoE Expert Cache**: `STRATA_EXPERT_REPACK_W64` (`gfx906`), `STRATA_EXPERT_REPACK_W32` + `NT` + `STRATA_MOE_SH9_EXACT` (`gfx1030`, with strict 2B alignment load/store guards).
   - **Dense / LM Head & Argmax**: `STRATA_Q6K_REPACK_W64`, `STRATA_Q4K_REPACK_W64`, `STRATA_W64_HEAD_V2`, `STRATA_W64_MMVQ_V2`, `STRATA_HEAD_FUSED_ARGMAX`, `STRATA_RDNA_Q4K_EXACT_LDS`, `STRATA_MMVF_WAVE`, `STRATA_EMBED_VRAM`.
   - **GDN / QSA / Router / PLE**: `STRATA_GDN_STEP_V3_W64` / `W32`, `STRATA_GDN_COMMIT_BATCH`, `STRATA_GDN_PAIR_QKVZ`, `STRATA_ROUTER_FUSED_V3`, `STRATA_QSA_ATTN_V3`, `STRATA_GR_EXACT_V2`, `STRATA_PLE_FUSE4`.
   - **Windows HIP 5.7 Hardening**: Tuned WDDM flush cadence (`STRATA_WDDM_FLUSH_US`), bounded GPU spin waits so no spin kernel outlives the engine, and `0` VGPR spill verification across modified kernels on `gfx906` and `gfx1030`.

---

## Credits & Kernel Provenance

Strata-SpecPipe builds directly upon open-source inference engines, formats, and GPU techniques. Here is what came from upstream/community work and what this fork built or improved on top:

| Upstream / Community Work | What We Used as Foundation | What Strata-SpecPipe Ported, Built, or Improved |
|---|---|---|
| **[Niko1221/Strata](https://github.com/Niko1221/Strata)** & upstream contributors *(e.g. `#783` `stuchapin909`)* (MIT) | Core inference runtime (`strata`), `--layer-split`, host-synced `--pipeline-windows 2`, native GDN/QSA/PLE/hyper-connection (`fused_gr`) kernels, MMVQ/IQ/Q4_K/Q6_K paths, MTP & DFlash2 integration | Designed Overlapped Speculative Pipeline (`--spec-pipe`, [PR #8124](https://github.com/Niko1221/Strata/pull/8124)): 2-parity `handoff_publish_vec4` / `handoff_unpack_vec4`, `AsyncL1` worker, N-stage generalization, non-P2P auto pinned bounce, OSP prefix branching, Stage-0 bonus-undo skip, eager fresh-window launch, adaptive EV2 + `LOWP_CAP2`, and experimental `STRATA_OSP_ALT_ROOTS`. |
| **RadixArk / DFlash2 & Qwen Team** | DFlash2 block-diffusion speculative drafter design (`block-input` taps) and Qwen4 hybrid GDN + QSA MoE architecture (`Qwen4-35B-A3B`) | Stage-0 DFlash2 split-pipeline (`STRATA_DF2_SPLIT_PIPE`, `SPLIT_CONT`), Stage-1 write-through tap bounce (`STRATA_DF2_TAP_WT`), fused context (`STRATA_DF2_CTX_FUSE`), FP16-KV attention v5 (`STRATA_DF2_ATTN_V5_F16KV`), repacked `Q4_0` weights & Wave32 SoA `Q4_K` head with fused top-k, and compact EN/VI/Code draft vocabularies. |
| **`ggml` / `llama.cpp` & AMD ROCm / TheRock Community** | GGUF `Q4_K`/`Q6_K`/`IQ4_NL`/`Q8_1` block layouts, ROCm LLVM/`rocBLAS`/HIP 5.7 toolchain, and community `gfx906` (Vega20/MI50) & `gfx1030` (RDNA2) wave-level optimization techniques | Heterogeneous Wave64 + Wave32 COv5 HIP 5.7 build (`tools/build_hetero_hip57.cmd`), zero-spill Wave64/Wave32 repacked MoE expert caches (`W64`, `W32`, `NT`, `SH9_EXACT` with strict 2B alignment guards), Wave64 `Q6_K`/`Q4_K` dense & LM head + fused argmax, `GDN_STEP_V3_W64/W32` split-16 LDS streaming, `ROUTER_FUSED_V3`, `QSA_ATTN_V3`, and Windows WDDM hardening. |

---

## Documentation & Building from Source

- [`presets/README.md`](presets/README.md) — Ready-to-use Windows & Linux AMD launcher presets
- [`benchmarks/v0.1.0-alpha/README.md`](benchmarks/v0.1.0-alpha/README.md) — Raw benchmark JSONs, prompts & reproduction guide
- [`docs/SPEC_PIPE.md`](docs/SPEC_PIPE.md) — SpecPipe architecture, defaults, and benchmark regimes
- [`docs/MULTI_GPU.md`](docs/MULTI_GPU.md) — Multi-GPU split options and tuning
- [`docs/AMD_HIP.md`](docs/AMD_HIP.md) — AMD HIP setup (`gfx906`, `gfx1030`, RDNA3/4)
- [`docs/SOURCE_INSTALL.md`](docs/SOURCE_INSTALL.md) — Building from source on Windows / Linux / macOS
- [`docs/SETTINGS.md`](docs/SETTINGS.md) — Complete environment variable reference

Build heterogeneous COv5 fatbin on Windows HIP 5.7:

```powershell
tools\build_hetero_hip57.cmd
```

---

## Contributing — Community Contributions Welcome!

**Contributions of all kinds are warmly welcomed!** While current tuning was verified heavily on a 2-GPU heterogeneous AMD rig, **Strata-SpecPipe** is designed for asymmetric, non-P2P, and multi-GPU local AI systems across vendors.

### High-Impact Areas Where Community Help Is Needed

- **3-GPU & 4-GPU testing** (NVIDIA & AMD, P2P & non-P2P) to harden N-stage OSP hand-offs, event/flag coherence, and memory scaling.
- **Additional GPU architectures**: benchmarks and kernel tuning on **RDNA3 (`gfx1100`)**, **RDNA4 (`gfx1201`)**, **CDNA (`MI100` / `MI210` / `MI300`)**, and **NVIDIA Turing / Ampere / Ada / Blackwell**.
- **Linux ROCm 6.x / 7.x verification**: CI, build scripts, and decode parity logs on Linux multi-GPU hosts.
- **Pipeline & drafter research**: tuning multi-root Window B (`STRATA_OSP_ALT_ROOTS`), reducing fresh-window latency, and domain-specific draft vocabularies.

### PR & Verification Guidelines

To keep the engine fast and verifiable for everyone:
1. Keep experimental optimizations **opt-in by default** via environment flags until verified.
2. Verify **strict isolation** when opt-in features / `--spec-pipe` are off (`--pipeline-windows 0` unaffected).
3. Prove **greedy token-exact parity**: `384/384 MATCH` against the serial reference across benchmark prompts and deterministic `r1 == r2` across runs (plus `0-diff` unit self-tests for math/repack kernels).
4. Check compiled ELF kernel metadata for **`0` new VGPR spills** on target architectures.

Open an [Issue](https://github.com/tuandat3019/Strata-SpecPipe/issues) or submit a [Pull Request](https://github.com/tuandat3019/Strata-SpecPipe/pulls) with your hardware specs, commit hash, and benchmark logs.

---

## Strata-SpecPipe Maintainers & Contributors

*This section lists maintainers and contributors specifically for the **Strata-SpecPipe** project. Contributors who submit merged PRs, hardware benchmarks, or kernel fixes to [`tuandat3019/Strata-SpecPipe`](https://github.com/tuandat3019/Strata-SpecPipe) will be credited here.*

| Contributor | Role & Key Contributions |
|---|---|
| **[@tuandat3019](https://github.com/tuandat3019)** | Creator & Lead Maintainer — Overlapped Speculative Pipeline (`--spec-pipe` / [PR #8124](https://github.com/Niko1221/Strata/pull/8124)), heterogeneous COv5 HIP 5.7 build, Stage-0 DFlash2 split-pipe, native Wave64 (`gfx906`) & Wave32 (`gfx1030`) HIP kernels, presets, and benchmark suite. |

Want to see your name here? Fork `Strata-SpecPipe`, test on your GPUs or contribute a kernel/scheduler improvement, and open a PR!

---

## License & Upstream Attribution

**Strata-SpecPipe** is distributed under the **[MIT License](LICENSE)**.

Strata-SpecPipe is an independent fork derived from **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`Copyright (c) 2026 Niko1221 and the Strata contributors`, MIT License). The full original copyright notice and permission notice are preserved in [LICENSE](LICENSE). Strata-SpecPipe is developed and maintained independently and is not affiliated with or endorsed by the upstream Strata project.

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 tuandat3019 and the Strata-SpecPipe contributors
