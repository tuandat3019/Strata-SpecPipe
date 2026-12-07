# Raw Benchmarks & Independent Reproduction (`v0.1.0-alpha`)

All sanitized raw benchmark JSONs, hardware power/thermal telemetry, and prompt token-ID inputs backing the peak numbers in the root [README](../../README.md) and [`docs/SPEC_PIPE.md`](../../docs/SPEC_PIPE.md).

Local machine path prefixes have been sanitized to `<MODEL_DIR>`, `<NVME_MODEL_DIR>`, `<DATA_DIR>`, `<DRAFTER_DIR>`, `<ENGINE_DIR>`, `<UPSTREAM_V0228_DIR>`, and `<BUILD_DIR>`. All measured `tok/s`, latencies, acceptance rates, ADL power/temperature samples, `vs_ref` / `vs_same_card_plain`, `r1_eq_r2`, `blobs`, `err_lines`, `bad_lines`, and full `STRATA_*` environment maps are preserved verbatim.

---

## Test Platforms, Exact Versions & Models

- **OS & Build**: **Windows 11 (WDDM)** on **NVMe SSD**; **Strata-SpecPipe `v0.1.0-alpha`** heterogeneous COv5 HIP 5.7 build ([`tools/build_hetero_hip57.cmd`](../../tools/build_hetero_hip57.cmd)) vs **Official Upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.28` (`0.1.75.1`, commit `ecd2427a19c2`)** & **`0.1.73`**
- **GPUs**: Non-P2P **AMD Radeon Pro VII / MI50 (`gfx906`, 16 GB HBM2 — tested at both 130 W SPPT cap and Stock 190 W no-cap)** + **AMD Radeon RX 6800 (`gfx1030`, 16 GB GDDR6)**
- **Dual-GPU Model**: **`Qwen4-35B-A3B-Heretic` `Q4_K_M`** (`pack-trunk40`, `q4_lite`, `--kv int8`, `--max-context 131072`) with `K=22` Stage-0 DFlash2 (`qwen4-dflash2-q4_0.df2p`)
- **Single-GPU 16 GB Model**: **`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_S`** (`trunk40` + `UD-Q4_K_XL` shard-2 PLE `IQ4_NL`, `--kv int8`, `--max-context 32768` for decode AB / `16384` + `STRATA_EMBED_VRAM=0` for display-GPU RX 6800 DFlash2 WDDM prefill headroom, 100% VRAM resident `10,240/10,240` slots on SpecPipe)

### Understanding "Lossless" in These Files

1. **Kernel Unit Self-Tests (`0-ULP` bit-exact on tested shapes)**: Engine startup checks `q6k_repack_w64`, `q4k_repack_w64`, `q6k_repack_w64 head+argmax`, `repack[W32_TILED2]`, `repack[W64_TILED4]`, `STRATA_GR_EXACT_V2`, `STRATA_DF2_ATTN_V5_F16KV`, and `STRATA_MMVF_WAVE` against plain reference kernels (`0-diff PASS`).
2. **End-to-End Decode Parity (`384/384` greedy token-exact)**: Every promoted arm checks `384/384 MATCH` against the serial/same-card plain reference on [`tech.txt`](prompts/tech.txt), [`code.txt`](prompts/code.txt), [`long.txt`](prompts/long.txt), [`viet.txt`](prompts/viet.txt), deterministic `r1_eq_r2 == true` across two measured `384`-token runs, `blobs == ["0/0", "0/0"]`, and empty `err_lines` / `bad_lines`.

---

## Published Files

| File | Scope & Versions | Headline Verified Peak Numbers (`384/384 MATCH`, `r1 == r2`) |
|---|---|---|
| [`dual_gpu_stock190w_summary.json`](dual_gpu_stock190w_summary.json) | **Dual-GPU Peak (`v0.1.0-alpha`, MI50 Stock 190 W vs 130 W, `Q4`: `Heretic Q4_K_M`)** | `64k_envi` `tech`: **`181.79 avg / 182.15 best tok/s`** (`108.3 W` avg, `80 °C`); `72k_code_envi` 4-prompt mean: **`161.37 avg / 161.76 best tok/s`** (`4/4` lossless); post-fix sanity: `178.10 / 178.36` @ `130 W` |
| [`wave411b_part3_summary.json`](wave411b_part3_summary.json) | **Dual-GPU Peak (`v0.1.0-alpha`, MI50 130 W SPPT cap, `Q4`: `Heretic Q4_K_M`)** | `64k_envi` `tech`: **`177.97 avg / 178.22 best tok/s`** (`157.77` mean); `72k_code_envi`: **`157.88 avg / 158.35 best tok/s`** 4-prompt mean (`code`: `163.79 / 163.98`) |
| [`single_gpu_ud_iq2s_ab.json`](single_gpu_ud_iq2s_ab.json) | **Single-GPU 16 GB (`Q2`: `UD-IQ2_S`, Upstream `v0.2.28` / `0.1.73` vs SpecPipe `v0.1.0-alpha`)** | **RX 6800 DFlash2 (`GPU_MAX_HW_QUEUES=8`)**: `tech` **`155.42 / 155.53`**, `code` **`125.69 / 129.14`** vs Upstream `v0.2.28` Plain `86.26 / 81.24`, Upstream MTP `52.52 / 53.24` (`2,526 MiB` MTP spills `1.30 GiB` experts to RAM -> `blobs=4868/5100`; *not a pure drafter-algorithm comparison*), Upstream DFlash2 rejected (`rc=1`)<br>**MI50 (`gfx906`, unsupported on Upstream Windows)**: DFlash2 **`132.62 / 133.63`** @ Stock 190 W (`132.4 W`, `92 °C`) & **`110.89 / 111.75`** @ 130 W (`93.0 W`, `80 °C`) |
| [`prefill_pp_summary.json`](prefill_pp_summary.json) | **Prompt Processing / Prefill (`PP tok/s`, Dual-GPU `Q4` & Single-GPU `Q2`)** | **Dual `Q4` `pp1891`**: Stock 190 W **`803.25 / 803.5`** (`2.35s`), 130 W **`752.75 / 753.0`** vs Upstream-shape serial `662.55`<br>**Single `Q2` `pp1891`**: RX 6800 Plain **`746.95 / 747.1`** (`2.53s`), RX 6800 DFlash2 **`739.65 / 742.8`** (`2.56s`, `--max-context 16384` + `STRATA_EMBED_VRAM=0`, `99.0%` of Plain), MI50 130 W **`395.25 / 396.7`** (`4.78s`) |
| [`nonosp_isolation_neutral.json`](nonosp_isolation_neutral.json) | Default non-OSP (`--pipeline-windows 0`, `Heretic Q4_K_M`) | `STRATA_SPLIT_OVERLAP=0`: `98.204 / 99.938`; `=1`: `101.774 / 104.000` (both `MATCH`) |
| [`wave410_summary.json`](wave410_summary.json), [`wave49_summary.json`](wave49_summary.json), [`wave46_summary.json`](wave46_summary.json) | Historical archival JSONs (`Heretic Q4_K_M`) | Retained for reproducibility of earlier released milestones |
| [`prompts/`](prompts/) | Prompt token IDs | Exact tokenized prompts (`tech.txt`, `code.txt`, `long.txt`, `viet.txt`) |

---

## Quick Verification & Independent Reproduction

1. **Validate all raw JSONs & extract headline metrics locally**:
   ```python
   import json, pathlib
   d190 = json.loads(pathlib.Path("benchmarks/v0.1.0-alpha/dual_gpu_stock190w_summary.json").read_text())
   print("Dual 190W 72k mean:", d190["dual_gpu_stock190w_72k_mean"])
   sg = json.loads(pathlib.Path("benchmarks/v0.1.0-alpha/single_gpu_ud_iq2s_ab.json").read_text())
   for r in sg["matrix"]:
       print(r["arm_id"], r["prompt_tag"], r["avg_decode_tps"], r["best_decode_tps"], r["blobs"])
   ```
2. **Launch directly with verified presets** (see [`presets/README.md`](../../presets/README.md)):
   ```powershell
   .\presets\amd-hetero-dflash2-64k.ps1 -DryRun
   .\presets\amd-single-rx6800-dflash2.ps1 -DryRun
   .\presets\amd-single-mi50-dflash2.ps1 -DryRun
   ```
