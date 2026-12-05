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

*(Measured on Windows 11 with a non-P2P AMD Radeon Pro VII `gfx906` @ 130 W SPPT cap + AMD Radeon RX 6800 `gfx1030` rig running Qwen4-35B-A3B `q4_lite` at 131K `--kv int8`, `--spec 2 --spec-min-p 0.50` on a local mixed-wave64 HIP 5.7 build.)*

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
| `STRATA_MTP_STAGE0=1` | `1` | Places MTP drafter on Stage 0 (`mtp_first`) so drafting runs on Stage 0 while Stage 1 verifies |
| `STRATA_SPLIT_OVERLAP=1` | `1` | Enables 2-parity GPU-flag hand-off overlap between Stage 0 and Stage 1 |
| `STRATA_PIPELINE_ASYNC_L1=1` | `1` | Runs Stage-1 `pl_commit_async` + next-window `pl_launch` on dedicated worker thread `strata-l1` concurrently with Stage-0 MTP `chain_launch` |
| `STRATA_PIPELINE_HIGH_PRIO=1` | `1` | Requests high-priority GPU streams for pipeline stages where supported (HIP/CUDA; safe fallback on Metal) |
| `STRATA_PIPELINE_LAZY_CHAIN=1` | `1` | Runs MTP chain steps lazily via `chain_extend` |
| `STRATA_PIPELINE_LOOKUP_RUN=1` | `1` | Keeps lookup-matched windows on the lookup continuation run |
| `STRATA_PIPELINE_HIT_MIN=0.30` | `0.30` | Speculative launch threshold based on rolling measured hit share (overridden if `STRATA_PIPELINE_THETA` or `STRATA_PIPELINE_HIT_MIN` is explicitly set) |

All settings and switches are listed in [SETTINGS.md](SETTINGS.md).

---

## How Non-P2P Multi-GPU Works Automatically

When peer access (`cudaDeviceCanAccessPeer`) is available (NVLink or PCIe P2P), SpecPipe uses direct device copies and event waits cleanly. When peer access is **not** available across the split GPUs:

- Mapped hand-off buffers and ready flags resolve `cudaHostGetDevicePointer` under each stage's own device context.
- `NativeEmbed` caches per-device mapped pointers atomically so cross-card lookups use the active GPU's device address.
- Stage-0 MTP (`mtp_first`) automatically enables an async pinned host residual mirror (`Verifier::final_R_host()`) and pinned host bounce transfers without failing or stalling on missing P2P.

---

## Attribution & License

This repository (**`Strata-SpecPipe`**) is an independent research & optimization fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) distributed under the upstream [MIT License](../LICENSE).
