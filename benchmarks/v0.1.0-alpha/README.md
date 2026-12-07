# Raw Benchmarks & Independent Reproduction (`v0.1.0-alpha`)

All raw benchmark JSONs and prompt token-ID inputs used for the **`v0.1.0-alpha — AMD Performance Preview`** numbers in the root [README](../../README.md) and [`docs/SPEC_PIPE.md`](../../docs/SPEC_PIPE.md).

Local machine path prefixes have been sanitized to `<MODEL_DIR>`, `<DATA_DIR>`, `<ENGINE_DIR>`, and `<BUILD_DIR>`. All measured `tok/s`, latencies, acceptance rates, `vs_ref`, `r1_eq_r2`, `blobs`, `err_lines`, `bad_lines`, and full `STRATA_*` environment maps are preserved verbatim.

---

## Test Rig & Verification Criteria

- **OS & Build**: Windows 11, heterogeneous COv5 fatbin built with [`tools/build_hetero_hip57.cmd`](../../tools/build_hetero_hip57.cmd) against Windows HIP 5.7
- **GPUs**: Non-P2P **AMD Radeon Pro VII (`gfx906`, 16 GB HBM2, 130 W SPPT cap)** + **AMD Radeon RX 6800 (`gfx1030`, 16 GB GDDR6)** (`CUDA1` Stage 0 layers `0..21`, `CUDA0` Stage 1 layers `22..39`)
- **Model**: `Qwen4-35B-A3B-Heretic` (`Q4_K_M`, `pack-trunk40`, `q4_lite`), `131072` max context, `--kv int8`
- **Drafter**: Stage-0 DFlash2 (`qwen4-dflash2-q4_0.df2p`, `--draft-cap 8 --spec 8 --spec-min-p 0.10 --suffix-draft 4`)

### Understanding "Lossless" in These Files

1. **Kernel Unit Self-Tests (`0-ULP / bit-exact` on tested shapes)**: Engine startup checks `q6k_repack_w64`, `q4k_repack_w64`, `repack[W32_TILED2]`, `repack[W64_TILED4]`, `STRATA_GR_EXACT_V2`, `STRATA_DF2_ATTN_V5_F16KV`, and `STRATA_MMVF_WAVE` against plain reference kernels (`0-diff PASS`).
2. **End-to-End Decode Verification (`384/384` greedy token-exact across 4 prompts)**: Each arm checks `vs_ref == "MATCH"` against the `--pipeline-windows 0` `p1` serial reference (`384` greedy tokens on [`tech.txt`](prompts/tech.txt), [`code.txt`](prompts/code.txt), [`long.txt`](prompts/long.txt), [`viet.txt`](prompts/viet.txt)) plus `r1_eq_r2 == true` across two measured runs, `blobs == ["0/0", "0/0"]`, and empty `err_lines` / `bad_lines`.

---

## Published Files

| File | Milestone | Key Verified Numbers (`384/384 MATCH`, `r1 == r2`) |
|---|---|---|
| [`wave411b_part3_summary.json`](wave411b_part3_summary.json) | **Wave 4.11b Part 3 (Highest Peak)** | `64k_envi` `tech`: **`177.97 avg / 178.22 best tok/s`** (`157.77` mean); `72k_code_envi`: **`157.88 avg / 158.35 best tok/s`** 4-prompt mean (`code`: `163.79 / 163.98`) |
| [`wave410_summary.json`](wave410_summary.json) | Wave 4.10 | `96k_envi` `tech`: `167.40 avg / 170.40 best tok/s` |
| [`wave49_summary.json`](wave49_summary.json) | Wave 4.9 | `96k_envi` `tech`: `151.04 avg / 153.12 best tok/s` |
| [`wave46_summary.json`](wave46_summary.json) | Wave 4.6 | `96k_envi` `tech`: `125.94 avg / 128.34 best tok/s` |
| [`nonosp_isolation_neutral.json`](nonosp_isolation_neutral.json) | Default non-OSP (`--pipeline-windows 0`) | `STRATA_SPLIT_OVERLAP=0`: `98.204 avg / 99.938 best`; `=1`: `101.774 avg / 104.000 best` (both `MATCH`) |
| [`prompts/`](prompts/) | Prompt token IDs | Exact tokenized prompts (`tech.txt`, `code.txt`, `long.txt`, `viet.txt`) used in all runs |

---

## Quick Verification & Independent Reproduction

1. **Validate all raw JSONs & extract headline metrics locally**:
   ```python
   import json, pathlib
   d = json.loads(pathlib.Path("benchmarks/v0.1.0-alpha/wave411b_part3_summary.json").read_text())
   for v in d["vocab_matrix_summary"]:
       print(v["vocab_tag"], v["mean_4p"], v["all4_lossless"], v["prompts"]["tech"])
   ```
2. **Run with the verified environment using a preset** (see [`presets/README.md`](../../presets/README.md)):
   ```powershell
   .\presets\amd-hetero-dflash2-64k.ps1 -StrataExe .\strata.exe -PackDir ... -DraftVocab ...
   ```
   Then feed prompts via the `--serve` line protocol (`GEN 64 ckpt=0 <ids>` warmup, followed by two `GEN 384 ckpt=0 <ids>` runs) and compare the emitted token sequences against a `--pipeline-windows 0` neutral serial reference run on the same weights.
