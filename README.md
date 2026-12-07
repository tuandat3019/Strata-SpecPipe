<p align="center">
  <img src="docs/assets/logo.png" width="160" alt="Strata-SpecPipe Logo">
</p>

<h1 align="center">Strata-SpecPipe</h1>

<p align="center">
  <b>Overlapped Speculative Pipeline (<code>--spec-pipe</code>), Stage-0 DFlash2 Split-Pipeline &amp; Native Wave64/Wave32 HIP Kernels for Windows 11, Asymmetric &amp; Non-P2P Multi-GPU Inference</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0ab887.svg" alt="MIT License"></a>
  <a href="https://github.com/tuandat3019/Strata-SpecPipe/releases/tag/v0.1.0-alpha"><img src="https://img.shields.io/badge/Release-v0.1.0--alpha-blue.svg" alt="v0.1.0-alpha"></a>
  <a href="https://github.com/tuandat3019/Strata-SpecPipe/pulls"><img src="https://img.shields.io/badge/PRs-welcome-2ea44f.svg" alt="PRs Welcome"></a>
  <a href="https://github.com/tuandat3019/Strata-SpecPipe/issues"><img src="https://img.shields.io/github/issues/tuandat3019/Strata-SpecPipe" alt="Issues"></a>
  <a href="https://github.com/Niko1221/Strata/pull/8124"><img src="https://img.shields.io/badge/Upstream_PR-%238124-0366d6.svg" alt="Upstream PR #8124"></a>
</p>

> **Early Preview — Actively Optimizing Every Day**: Strata-SpecPipe is under continuous day-and-night kernel and scheduler optimization. Today's **`v0.1.0-alpha`** numbers are **not the ceiling** — expect regular updates as additional fusion, drafter, and multi-GPU pipeline optimizations land.

**Strata-SpecPipe** is an independent multi-GPU inference engine fork built on [Niko1221/Strata](https://github.com/Niko1221/Strata) under the [MIT License](LICENSE). Designed specifically for real-world **Windows 11 (WDDM)** and **non-P2P PCIe** rigs without NVLink/xGMI, it unlocks native **Wave64 (`gfx906`: Radeon Pro VII / Instinct MI50/MI60 / Radeon VII)** and **Wave32 (`gfx1030`/`gfx1031`: RX 6000)** COv5 HIP 5.7 execution alongside N-stage overlapped speculative pipelining:

- **Dual-GPU Peak [`Q4` — `Qwen4-35B-A3B-Heretic Q4_K_M`, Windows 11 + NVMe SSD]**:
  - **Decode (`TG`)**: **`181.79 avg / 182.15 best tok/s`** (`2.74×` vs upstream sequential `66.23`, `2.07×` vs upstream `--pipeline-windows 2` `87.8`, **`384/384` greedy token-exact**, `0/0` RAM/file blobs).
  - **Prefill (`PP`)**: **`803.25 avg / 803.5 best tok/s`** on `pp1891` (`1,891` tokens, Stock 190 W; `752.75 avg` @ 130 W SPPT cap vs `662.55` upstream-shape serial).
- **Single-GPU 16 GB Peak [`Q2` — `unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_S`, Windows 11 + NVMe SSD]**:
  - **RX 6800 (`gfx1030`) DFlash2 (`Q2`)**: **`155.42 avg / 155.53 best tok/s`** (**`1.80×`** vs Upstream Plain `86.26`; **`2.96×`** vs Official Upstream `v0.2.28` MTP `52.52` in an end-to-end 16 GB comparison — *not a pure drafter-algorithm comparison*, since Upstream MTP uses `2,526 MiB` and spills `1.30 GiB` of experts to host RAM with `4,665–5,100` RAM reads/run while SpecPipe DFlash2 stays `100%` VRAM resident). **PP (`Q2`)**: up to **`746.95 avg / 747.1 best tok/s`** (`pp1891` Plain) and **`260.75 tok/s`** (`code` `62` tok, DFlash2).
  - **Radeon Pro VII / Instinct MI50 (`gfx906`) DFlash2 (`Q2`)**: **`132.62 avg / 133.63 best tok/s`** @ Stock 190 W (**`110.89 / 111.75 tok/s`** @ 130 W SPPT cap) and **`395.80 tok/s`** (`pp1891`, `130 W`) — running **100% natively on Windows** where Official Upstream `v0.2.28` fails to detect `gfx906` at all.

> **Prebuilt Release & One-Click Presets**: Grab [`strata-v0.1.0-alpha-win64-hip57-gfx906-gfx1030-q4_lite.zip`](https://github.com/tuandat3019/Strata-SpecPipe/releases/tag/v0.1.0-alpha), launch with [`presets/`](presets/README.md), and inspect every raw log in [`benchmarks/v0.1.0-alpha/`](benchmarks/v0.1.0-alpha/README.md).

---

## Author

Created and maintained by **[@tuandat3019](https://github.com/tuandat3019)** — author of Overlapped Speculative Pipelining (`--spec-pipe` / [Upstream PR #8124](https://github.com/Niko1221/Strata/pull/8124)), Stage-0 DFlash2 split-pipelining, heterogeneous Wave64 + Wave32 COv5 HIP 5.7 Windows builds, zero-spill Vega20/RDNA2 HIP kernels, and the Windows WDDM HIP hardware-queue DFlash2 fix.

---

## How `--spec-pipe` Works

<p align="center">
  <img src="docs/assets/architecture-specpipe.png" alt="Strata-SpecPipe Architecture and Timeline Diagram" width="100%">
</p>

- **Zero P2P Required**: `RX 6800` (Stage 0, layers `0–21`) and `Pro VII / MI50` (Stage 1, layers `22–39` + `Q6_K` Head) synchronize through mapped PCIe bounce buffers and GPU-flag spin-waiting (`2-parity`), hiding transfer latency via `AsyncL1` concurrency and `OSP` prefix branching.
- **Zero-Bubble Overlap**: Instead of stalling Stage 0 while Stage 1 finishes and drafts (`66.2 tok/s`), Stage-0 DFlash2 (`~1.8 ms/round`) feeds window `W+1` immediately onto `RX 6800` while `MI50` completes and commits window `W`.

---

## Who This Project Is For & System Requirements

- **Mixed & Legacy AMD Builders (Windows 11 / Linux)**: Pair workstation/datacenter **Vega 20 (`gfx906`: MI50 / MI60 / Radeon Pro VII / Radeon VII)** with **RDNA 2 (`gfx1030` / `gfx1031`: RX 6700 XT / 6800 / 6900 XT)**, or run either architecture standalone.
- **RDNA 3 / RDNA 4 & Consumer Multi-GPU Rigs (2–4 GPUs, AMD or NVIDIA)**: Scale MoE inference across PCIe slots **without NVLink or xGMI P2P**, using automatic non-P2P mapped bounce and `AsyncL1` concurrency (`--spec-pipe`).
- **Mandatory Hardware Note — Use an NVMe SSD**: Model `pack/` files, `--ple-gguf` tables, and dense trunks stream directly via unbuffered SSD I/O. **Always store model/pack files on an NVMe SSD** — running from a mechanical HDD collapses prompt ingestion and tier throughput.

---

## Peak Benchmarks vs. Official Upstream Strata

### 1. Dual-GPU Non-P2P Peak — Model: `Q4` (`Qwen4-35B-A3B-Heretic Q4_K_M`, Windows 11 NVMe SSD)

> **Engine Versions**: **Strata-SpecPipe `v0.1.0-alpha`** (`COv5 HIP 5.7`, `K=22` Stage-0 DFlash2 `qwen4-dflash2-q4_0.df2p`) vs **Upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata)** Dual-GPU MTP baselines (`--layer-split 20 --pipeline-windows 0` and `--layer-split 18 --pipeline-windows 2`). Note that current Official Upstream Windows releases (`v0.2.28`) cannot run MI50 (`gfx906`) on Windows at all.
>
> **Model Quant (`Q4`)**: `Qwen4-35B-A3B-Heretic` (**`Q4_K_M`**, `pack-trunk40`, `q4_lite`, `--kv int8`, `--max-context 131072`) on non-P2P **Radeon Pro VII / MI50 (`gfx906`, 16 GB HBM2)** + **RX 6800 (`gfx1030`, 16 GB GDDR6)**.

<p align="center">
  <img src="docs/assets/benchmark-dual-gpu.png" alt="Dual-GPU Q4 Peak Performance Chart" width="100%">
</p>

| Configuration (`Q4` — `Heretic Q4_K_M`) | Engine / Draft | MI50 Power Mode | `tech` (avg / best `tok/s`) | 4-Prompt Mean (`72k_code_envi`) | vs Upstream Seq | Correctness |
|---|---|---|---|---|---|---|
| **Upstream Strata Sequential** (`Q4`) | `--layer-split 20 --pipeline-windows 0` (MTP) | `—` | `66.23` | `—` | `1.00×` | `MATCH` |
| **Upstream Strata Host-Synced** (`Q4`) | `--layer-split 18 --pipeline-windows 2` (MTP) | `—` | `87.80` *(87.6–87.9)* | `—` | `1.33×` | `MATCH` |
| **SpecPipe `v0.1.0-alpha` (130 W SPPT Cap)** (`Q4`) | `64k_envi` (`tech`) / `72k_code_envi` (mean), Stage-0 DFlash2 | `130 W` SPPT Cap | **`177.97 / 178.22`** *(73.5% acc)* | **`157.88 / 158.35`** | **`2.69×`** | **`384/384 MATCH`**, `r1==r2`, `0/0` blobs |
| **SpecPipe `v0.1.0-alpha` (Stock 190 W)** (`Q4`) | `64k_envi` (`tech`) / `72k_code_envi` (mean), Stage-0 DFlash2 | Stock **`190 W`** (No-Cap) | **`181.79 / 182.15`** *(73.1% acc)* | **`161.37 / 161.76`** | **`2.74×`** | **`384/384 MATCH`**, `r1==r2`, `0/0` blobs |

<p align="center">
  <img src="docs/assets/benchmark-dual-power-thermal.png" alt="MI50 130W SPPT Cap vs Stock 190W Power and Thermal Telemetry" width="100%">
</p>

<details>
<summary>Full Dual-GPU <code>Q4</code> (`Heretic Q4_K_M`) 4-Prompt Matrix (`130 W` Cap vs Stock `190 W` + Live <code>atiadlxx.dll</code> ADL Power/Hotspot Telemetry)</summary>

| Prompt (`72k_code_envi`, `Q4`) | `130 W` Cap (avg / best) | Stock `190 W` No-Cap (avg / best) | MI50 ADL Power (Stock 190 W) | MI50 Max Hotspot (Stock 190 W) | Token-Exact |
|---|---|---|---|---|---|
| **`tech`** | `175.41 / 176.36` | **`180.20 / 180.78`** | `105.8 W` avg / `160 W` max | `75 °C` | `384/384 MATCH` |
| **`code`** | `163.79 / 163.98` | **`168.32 / 168.49`** | `104.0 W` avg / `143 W` max | `74 °C` | `384/384 MATCH` |
| **`long`** | `145.70 / 145.93` | **`148.20 / 148.99`** | `119.7 W` avg / `199 W` max | `88 °C` | `384/384 MATCH` |
| **`viet`** | `146.62 / 147.14` | **`148.78 / 148.80`** | `98.3 W` avg / `135 W` max | `67 °C` | `384/384 MATCH` |
| **4-Prompt Mean (`72k_code_envi`, `Q4`)** | **`157.88 / 158.35`** | **`161.37 / 161.76`** | `—` | `—` | **`4/4 MATCH`** |

- **`64k_envi` (`tech`, `Q4`) Stock 190 W telemetry**: `181.79 avg / 182.15 best tok/s` (`108.3 W` avg / `151 W` max, `80 °C` max hotspot).
- **Default Non-OSP Isolation (`Q4`, `--pipeline-windows 0`, neutral flags off)**: `98.20 tok/s` (`STRATA_SPLIT_OVERLAP=0`) and `101.77 tok/s` (`=1`), both `384/384 MATCH` ([`nonosp_isolation_neutral.json`](benchmarks/v0.1.0-alpha/nonosp_isolation_neutral.json)).

</details>

---

### 2. Single-GPU 16 GB Peak & Fair Comparison — Model: `Q2` (`unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_S`)

> **Engine Versions**: **Official Upstream `Niko1221/Strata v0.2.28` (`engine 0.1.75.1`, commit `ecd2427a19c2`)** & **`0.1.73`** vs **Strata-SpecPipe `v0.1.0-alpha` (`COv5 HIP 5.7`)** on **Windows 11 (NVMe SSD)**.
>
> **Model Quant (`Q2`)**: **`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_S`** (`trunk40` + `UD-Q4_K_XL` shard-2 PLE `IQ4_NL`, `--kv int8`, `--max-context 32768`, `--vram-reserve-mib 512`, 1 warmup + 2 × `384`-token measured runs).

<p align="center">
  <img src="docs/assets/benchmark-single-gpu.png" alt="Single-GPU 16 GB Q2 Comparison Chart" width="100%">
</p>

| GPU (`16 GB VRAM`, `Q2` — `UD-IQ2_S`) | Build & Draft Mode | `tech` (avg / best `tok/s`) | `code` (avg / best `tok/s`) | Main Cache Hit / VRAM | Notes & Power / Thermal Telemetry |
|---|---|---|---|---|---|
| **RX 6800** (`gfx1030`) | **Upstream `v0.2.28` DFlash2** | `ERR (rc=1)` | `ERR (rc=1)` | `—` | Rejected at startup: *"not the Flash-Next drafter this engine was written for"* |
| **RX 6800** (`gfx1030`) | **Upstream `v0.2.28` MTP** (`Q8_0`/`--mtp-q4 all`) | `52.52 / 52.86` *(72.4% acc)* | `53.24 / 53.95` *(81.0% acc)* | `9,717 / 10,240` slots (`4,665–5,100` RAM blobs, `eq=False`) | `2,526 MiB` MTP layer evicts `1.30 GiB` experts to RAM, adding PCIe/CPU waits |
| **RX 6800** (`gfx1030`) | **Upstream `v0.2.28` Plain** (`--spec 2`) | `86.26 / 86.52` | `81.24 / 81.42` | `10,240 / 10,240` (`0/0` blobs) | Official upstream manifest notes *"not tested on a real RX 6000 card"* |
| **RX 6800** (`gfx1030`) | **SpecPipe `v0.1.0-alpha` Plain** (`--spec 2`) | `90.64 / 91.19` | `83.41 / 83.98` | `10,240 / 10,240` (`0/0` blobs) | `+5.1%` over Upstream `v0.2.28` Plain; `384/384 MATCH`, `r1 == r2` |
| **RX 6800** (`gfx1030`) | **SpecPipe `v0.1.0-alpha` DFlash2** (`cap=6`, `HWQ=8`) | **`155.42 / 155.53`** *(71.3% acc)* | **`125.69 / 129.14`** *(59.4% acc)* | **`10,240 / 10,240`** (`0/0` blobs) | **`1.80×`** vs Upstream Plain (`86.26`); **`2.96×`** vs Upstream MTP (`52.52`, *not a pure drafter-algorithm comparison: Upstream MTP spills `1.30 GiB` experts to RAM on 16 GB VRAM*); `0` PAL errors |
| **Pro VII / MI50** (`gfx906`) | **Upstream `v0.2.28`** (`0.1.75.1`) | `Unsupported` | `Unsupported` | `—` | Fails on Windows: `"strata-device: no ROCm-capable device is detected"` (`rc=1`) |
| **Pro VII / MI50** (`gfx906`) | **SpecPipe Plain (`130 W` SPPT Cap)** | `75.02 / 75.66` | `75.69 / 76.75` | `10,240 / 10,240` (`0/0` blobs) | Native Wave64 COv5 HIP 5.7 on Windows 11 (`384/384 MATCH`) |
| **Pro VII / MI50** (`gfx906`) | **SpecPipe Plain (Stock `190 W` No-Cap)** | `82.81 / 83.80` | `78.17 / 79.49` | `10,240 / 10,240` (`0/0` blobs) | `120.6–123.0 W` avg / `148 W` max, `83–88 °C` max hotspot |
| **Pro VII / MI50** (`gfx906`) | **SpecPipe DFlash2 (`130 W` SPPT Cap)** | `110.89 / 111.75` *(71.4% acc)* | `95.41 / 95.86` *(58.5% acc)* | `10,240 / 10,240` (`0/0` blobs) | Cool & quiet power cap: `93.0 W` avg / `140 W` max, **`80 °C`** max hotspot |
| **Pro VII / MI50** (`gfx906`) | **SpecPipe DFlash2 (Stock `190 W` No-Cap)** | **`132.62 / 133.63`** *(71.4% acc)* | **`110.88 / 112.00`** *(58.5% acc)* | **`10,240 / 10,240`** (`0/0` blobs) | **`+53.7%`** faster than Upstream RX 6800 Plain (`86.26`); `132.4–136.4 W` avg / `163 W` max, **`92 °C`** |

> **Important Fairness Note — `2.96×` vs. Upstream MTP Is Not a Pure Drafter-Algorithm Comparison**: On this 16 GB RX 6800 (`Q2` `UD-IQ2_S`), Official Upstream `v0.2.28` MTP (`Q8_0`/`Q4_0`, `--mtp-q4 all`) consumes `2,526 MiB` VRAM, shrinking the main expert cache from `10,240` to `9,717` slots (`1.30 GiB` of routed experts evicted to host RAM -> `4,665–5,100` host-RAM expert reads per `384`-token run). By contrast, SpecPipe DFlash2 (`~556 MiB` total with `--df2-head-q4`) keeps **`10,240/10,240`** experts resident in VRAM (`0/0` RAM/file blobs). Thus, the **`2.96×`** gap (`155.42` vs `52.52 tok/s`) reflects the combined effect of drafter speed and eliminating 16 GB VRAM-to-RAM expert spillover — not a pure isolated algorithm comparison under equal VRAM residency.

---

### 3. Prompt Processing / Prefill (`PP tok/s`) Benchmarks (`Q4` Dual-GPU & `Q2` Single-GPU)

All Prompt Processing metrics are uncached (`0 reused + N read`) measured speeds stored in [`prefill_pp_summary.json`](benchmarks/v0.1.0-alpha/prefill_pp_summary.json):

<p align="center">
  <img src="docs/assets/benchmark-prefill-pp.png" alt="Prompt Processing Prefill PP Speed Chart" width="100%">
</p>

| Setup & Quant | Mode / Build | `pp1891` (`1,891` tok) avg / best `tok/s` | `tech` (`97` tok) `tok/s` | `code` (`62` tok) `tok/s` | Key Takeaways |
|---|---|---|---|---|---|
| **Dual-GPU [`Q4` `Heretic Q4_K_M`]** | Upstream-Shape Serial (`cut=17`, `130 W`) | `662.55 / 663.0` | `—` | `—` | Sequential cut-17 baseline |
| **Dual-GPU [`Q4` `Heretic Q4_K_M`]** | SpecPipe Serial (`cut=22`, RX 6800 Primary, `130 W`) | `771.20 / 771.7` | `—` | `—` | Primary-on-RX6800 `pp1891` baseline |
| **Dual-GPU [`Q4` `Heretic Q4_K_M`]** | **SpecPipe `v0.1.0-alpha` (`130 W` SPPT Cap)** | `752.75 / 753.0` | `175.65` | `140.45` | `viet` (`78` tok): `149.50 tok/s` |
| **Dual-GPU [`Q4` `Heretic Q4_K_M`]** | **SpecPipe `v0.1.0-alpha` (Stock `190 W` No-Cap)** | **`803.25 / 803.5`** | **`178.20`** | **`144.20`** | Fastest overall prefill; `viet` (`78` tok): `149.80 avg / 151.5 best` |
| **RX 6800 [`Q2` `UD-IQ2_S`]** | Upstream `v0.2.28` / `0.1.73` Plain | `714.40 / 747.2` *(0.1.73)* | `115.00` *(v0.2.28)* | `185.65` *(v0.2.28)* | `0/0` blobs |
| **RX 6800 [`Q2` `UD-IQ2_S`]** | Upstream `v0.2.28` MTP (`Q8_0`/`Q4_0`) | `—` | `10.95` | `136.75` | `97`-tok `tech` collapses to `11.0 tok/s` due to RAM expert spillover |
| **RX 6800 [`Q2` `UD-IQ2_S`]** | **SpecPipe `v0.1.0-alpha` Plain** (`--spec 2`) | **`746.95 / 747.1`** | `98.35` | `218.05` | Fastest single-GPU long prefill (`2.53 s` for `1,891` tok, `0/0` blobs) |
| **RX 6800 [`Q2` `UD-IQ2_S`]** | **SpecPipe `v0.1.0-alpha` DFlash2** (`cap=6`) | `177.10 / 177.3` | `102.85` | **`260.75`** | Fastest short `code` latency (`237.5 ms`), whereas `pp1891` uses Plain fast path best |
| **Pro VII / MI50 [`Q2` `UD-IQ2_S`]** | **SpecPipe DFlash2 (`130 W` SPPT Cap)** | `395.25 / 396.7` | `10.70` | `183.75` | `pp1891` Plain matches (`395.80 tok/s`); 130 W throttles `97`-tok FP16 path |
| **Pro VII / MI50 [`Q2` `UD-IQ2_S`]** | **SpecPipe DFlash2 (Stock `190 W` No-Cap)** | `—` | **`52.85`** | **`220.60`** | Stock `190 W` lifts `97`-tok `tech` prefill **`~4.9×`** (`10.7 -> 52.9 tok/s`) |

---

## Real Windows 11 Pre-Optimization Hurdles Solved Here

Before these fixes, running Qwen4 MoE fast on heterogeneous or mid-VRAM AMD GPUs on Windows 11 hit four hard walls:

1. **Vega 20 (`gfx906`) Invisible on Upstream Windows**: Official upstream Windows builds omit `gfx906` machine code (`no ROCm-capable device is detected`). Our COv5 HIP 5.7 fatbin ([`tools/build_hetero_hip57.cmd`](tools/build_hetero_hip57.cmd)) + native Wave64 kernels enable both standalone MI50/Pro VII (`132.62 tok/s` on `Q2`) and mixed `gfx906 + gfx1030` pipelines (`181.79 tok/s` on `Q4`).
2. **Official Upstream `v0.2.28` Rejects Qwen4 DFlash2 on RX 6800, While Larger MTP Spills Experts to RAM**: Upstream `v0.2.28` rejects the Qwen4 DFlash2 drafter (`rc=1`). Meanwhile, Upstream's larger MTP footprint (`2,526 MiB` VRAM even with `--mtp-q4 all`) pushes a 16 GB card below `10,240` resident slots on `Q2 UD-IQ2_S`, forcing `~4,665–5,100` host-RAM expert reads per request and bottlenecking RX 6800 at `52.52 tok/s` due to VRAM capacity spillover rather than drafter math alone. DFlash2 (`~556 MiB` total with `--df2-head-q4`) fits cleanly inside 16 GB and keeps all `10,240` experts in VRAM (`0/0` blobs).
3. **Windows HIP 5.7 `palvirtual.cpp:408` Queue Multiplexing Failure on Single-GPU RX 6800 DFlash2**: Enabling DFlash2 adds 2 non-blocking streams on top of the verifier's 4 streams, exceeding ROCclr's default `GPU_MAX_HW_QUEUES=4` limit on Windows WDDM and failing `PAL failed to submit CMD!` once verify graphs expand at `T >= 2`. SpecPipe now automatically sets `GPU_MAX_HW_QUEUES=8` on Windows before the first HIP API call **only for single-GPU DFlash2** (keeping Dual-GPU `--layer-split` at 4 queues so cross-GPU hand-offs stay fast).
4. **Upstream RDNA2 Build Metadata Warning**: Official `v0.2.28` notes *"built, not tested on a real RX 6000 card"*. Every single SpecPipe RX 6800 number here is measured on real RX 6800 silicon with `384/384` greedy token-exact verification.

---

## Verification Precision: Kernel Bit-Exact vs. End-to-End Token-Exact Parity

We distinguish explicitly between **kernel-level bitwise agreement** and **end-to-end greedy token parity**:

1. **Kernel Unit Self-Tests (`0-ULP` bit-exact on tested shapes)**: Engine startup verifies modified kernels against plain references (`0-diff PASS`) — `q6k_repack_w64`, `q4k_repack_w64`, `q6k_repack_w64 head+argmax`, `repack[W32_TILED2]`, `repack[W64_TILED4]`, `STRATA_GR_EXACT_V2`, `STRATA_DF2_ATTN_V5_F16KV`, and `STRATA_MMVF_WAVE` — with `0` VGPR register spills on modified `gfx906` / `gfx1030` kernels.
2. **End-to-End Decode Parity (`384/384` greedy token-exact)**: All promoted SpecPipe Dual-GPU (`Q4`) and Single-GPU (`Q2`) arms achieve **`384/384 MATCH`** against their serial/same-card plain references and deterministic **`r1 == r2`** repeatability with `0/0` RAM/file blobs and empty `err_lines`/`bad_lines`. (Greedy token-exact parity across the tested prompts is not a claim of full-pipeline bitwise FP identity across arbitrary sampling/hardware.)

---

## Quick Start (`presets/`) & Building from Source

Use the ready-to-run launchers in [`presets/`](presets/README.md) (all support `-DryRun` / `DRY_RUN=1`):

```powershell
# Preview Dual-GPU (Q4) peak preset or Single-GPU (Q2) RX 6800 / MI50 DFlash2 presets:
.\presets\amd-hetero-dflash2-64k.ps1 -DryRun
.\presets\amd-single-rx6800-dflash2.ps1 -DryRun
.\presets\amd-single-mi50-dflash2.ps1 -DryRun

# Build the heterogeneous Wave64 (gfx906) + Wave32 (gfx1030) COv5 binary on Windows HIP 5.7:
tools\build_hetero_hip57.cmd
```

See [`docs/SPEC_PIPE.md`](docs/SPEC_PIPE.md), [`docs/MULTI_GPU.md`](docs/MULTI_GPU.md), [`docs/AMD_HIP.md`](docs/AMD_HIP.md), [`docs/SOURCE_INSTALL.md`](docs/SOURCE_INSTALL.md), and [`docs/SETTINGS.md`](docs/SETTINGS.md).

---

## Credits & Kernel Provenance

| Upstream / Community Work | What We Used as Foundation | What Strata-SpecPipe Built or Improved |
|---|---|---|
| **[Niko1221/Strata](https://github.com/Niko1221/Strata)** & contributors *(e.g. `#783` `stuchapin909`)* (MIT) | Core engine (`strata`), `--layer-split`, `--pipeline-windows 2`, native GDN/QSA/PLE/`fused_gr`, MMVQ/IQ/Q4_K/Q6_K, MTP & DFlash2 | Overlapped Speculative Pipeline (`--spec-pipe`, [PR #8124](https://github.com/Niko1221/Strata/pull/8124)): 2-parity GPU-flag hand-off, `AsyncL1`, N-stage non-P2P bounce, OSP prefix branching, bonus-undo skip, eager fresh launch, adaptive EV2 + `LOWP_CAP2` |
| **RadixArk / DFlash2 & Qwen Team** | DFlash2 block-diffusion drafter design & Qwen4 hybrid GDN + QSA MoE architecture | Stage-0 DFlash2 split-pipe (`SPLIT_CONT`, `TAP_WT`), `CTX_FUSE`, `ATTN_V5_F16KV`, repacked `Q4_0` & Wave32 SoA `Q4_K` fused top-k head, compact EN/VI/Code draft vocabs |
| **`ggml` / `llama.cpp` & AMD ROCm / TheRock Community** | GGUF `Q4_K`/`Q6_K`/`IQ4_NL`/`Q8_1`, ROCm LLVM/`rocBLAS`/HIP 5.7 toolchain, Vega20/RDNA2 wave techniques | Heterogeneous Wave64 (`gfx906`) + Wave32 (`gfx1030`) COv5 build, zero-spill repacked MoE/Dense/Head + `GDN_STEP_V3_W64/W32`, `ROUTER_FUSED_V3`, `QSA_ATTN_V3`, Windows `GPU_MAX_HW_QUEUES=8` single-GPU DFlash2 fix |

---

## Contributing

Open an [Issue](https://github.com/tuandat3019/Strata-SpecPipe/issues) or [Pull Request](https://github.com/tuandat3019/Strata-SpecPipe/pulls) — we especially welcome 3–4 GPU PCIe scaling reports, RDNA3 (`gfx1100`) / RDNA4 (`gfx1201`) / CDNA (`MI100+`) / NVIDIA benchmarks, and Linux ROCm 6/7 verification logs. Keep opt-in flags isolated, prove `384/384 MATCH` + `r1 == r2`, and verify `0` new VGPR spills.

## License & Upstream Attribution

**Strata-SpecPipe** is distributed under the **[MIT License](LICENSE)**, derived independently from **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`Copyright (c) 2026 Niko1221 and the Strata contributors`, MIT License). Strata-SpecPipe is not affiliated with or endorsed by the upstream Strata project.

```text
Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 tuandat3019 and the Strata-SpecPipe contributors
```
