# Wave 5.0 Coherent Benchmarks (`Qwen4-35B-A3B-Heretic Q4_K_M`, Non-P2P Dual AMD)

All runs below were captured on Windows 11 with a non-P2P heterogeneous pair (**Radeon Pro VII / MI50 `gfx906`, 16 GB HBM2** + **RX 6800 `gfx1030`, 16 GB GDDR6**, `--layer-split 22`, `--kv int8`, `--max-context 131072`, `gen=384` tokens/run, `0/0` RAM/file blobs, quiet desktop `0%` display encoder).

> **Power cap note**: All Wave 5.0 DFlash2 numbers below were measured with the MI50 locked at its **`130 W` SPPT power cap**. Wave 5.0 has not yet been re-benchmarked uncapped at Stock `190 W`; at `130 W`, Wave 5.0's 4-prompt balanced mean (`160.44` coherent / `161.99` showdown) already surpasses Wave 4.11b Stock `190 W` (`161.37`).

---

## 1. Wave 4.11b (`v0.1.0-alpha`) vs Wave 5.0 (`DFlash2` Stage-0, `K=22`)

| Prompt | Wave 4.11b (`130 W`, `72k_code_envi`) avg / best | Wave 4.11b (`Stock 190 W`, `72k_code_envi`) avg / best | Wave 5.0 Showdown (`130 W`, `64k_clean_envi`) avg / best | Wave 5.0 Coherent (`130 W`, `64k_clean_envi`) avg / best | Lossless / Retries |
|---|---|---|---|---|---|
| **`tech`** | `175.41 / 176.36` | `180.20 / 180.78` | `174.39 / 175.78` | `172.53 / 173.45` *(cert10 peak `177.11`)* | `MATCH` / `0` |
| **`code`** | `163.79 / 163.98` | `168.32 / 168.49` | `168.97 / 169.60` | `167.67 / 168.80` *(cert5 peak `169.15`)* | `MATCH` / `0` |
| **`long`** | `145.70 / 145.93` | `148.20 / 148.99` | `154.99 / 155.16` | `153.23 / 153.47` | `MATCH` / `0` |
| **`viet`** | `146.62 / 147.14` | `148.78 / 148.80` | `149.61 / 150.83` | `148.32 / 149.59` | `MATCH` / `0` |
| **4-Prompt Mean** | **`157.88 / 158.35`** | **`161.37 / 161.76`** | **`161.99 / 162.84`** (`+4.11` vs 4.11b 130 W) | **`160.44 / 161.33`** (`+2.56` vs 4.11b 130 W) | **`4/4 MATCH`** |

*(Wave 4.11b `tech`-tuned `64k_envi` reference: `177.97 / 178.22` at `130 W`, `181.79 / 182.15` at `Stock 190 W` — where `code` was `160.55` vs Wave 5.0's **`167.67–168.97`**.)*

---

## 2. Coherent Stability & Mapped Hand-off Isolation

- **4-Prompt Quiet Certification** ([`wave5_final_coherent_4p.json`](wave5_final_coherent_4p.json)): `160.439 tok/s` mean (`med 160.917`, `best_mean 161.326`), `4/4 MATCH`, `0` WDDM timeouts.
- **Repeated Stability Sweeps**:
  - [`wave5_final_coherent_cert10.json`](wave5_final_coherent_cert10.json): `tech` **`10/10 PASS`** at `172.195 tok/s` (`min 171.368`, `max 174.115`, single-run peak **`177.114`**), `0` timeouts.
  - [`wave5_final_coherent_cert5.json`](wave5_final_coherent_cert5.json): `code` **`5/5 PASS`** at `166.915 tok/s` (`min 166.524`, `max 167.269`, single-run peak **`169.148`**), `0` timeouts.
- **Coherent Hand-off Isolation A/B (`tech` + `long`)** ([`wave5_coherent_ab_tl.json`](wave5_coherent_ab_tl.json)):
  - `STRATA_OSP_COHERENT_FLAGS=0`: failed parity `@106(25!=466)` on `tech` (`mean_tl 157.141 tok/s`).
  - `STRATA_OSP_COHERENT_FLAGS=1` + `STRATA_COHERENT_SPIN_BACKOFF=1`: **`162.740 tok/s`** (`+5.599 tok/s`), `3/3 MATCH`, `0` retries.

---

## 3. Clean PR `#8124` `--mtp` OSP A/B (All Non-`#8124` Flags Forced `0`)

Measured in [`pr8124_mtp_4arm_ab.json`](pr8124_mtp_4arm_ab.json) with `--layer-split 22 --mtp --mtp-q4 head --spec 2 --spec-min-p 0.50 --max-context 8192 --conversation-cache-mib 0`, `runs=3`, `0/0` blobs, `0` timeouts:

| Arm | `tech` med (`tok/s`) | `code` med (`tok/s`) | Mean (`tok/s`) | Parity / Status |
|---|---|---|---|---|
| `pw=0` (`STRATA_MTP_STAGE0=0`) | `—` | `—` | `0.0` | `ERR mtp prefill: out of memory` (`MI50`) |
| `pw=2` upstream (`STRATA_MTP_STAGE0=0`) | `—` | `—` | `0.0` | `ERR mtp prefill: out of memory` (`MI50`) |
| `pw=2` Stage-0 MTP (`STRATA_SPLIT_OVERLAP=0`) | `133.545` (`12.32 ms`) | `122.442` (`12.01 ms`) | `127.993` | `3/3 MATCH`, `0/0` blobs |
| **Full PR `#8124` OSP + Coherent (`STRATA_SPLIT_OVERLAP=1`)** | **`146.577`** (`+9.76%`, `11.09 ms`) | **`138.453`** (`+13.08%`, `10.48 ms`) | **`142.515`** (**`+11.35%`**) | **`3/3 MATCH`**, `0/0` blobs |

---

## Raw Files

- [`wave5_final_showdown.json`](wave5_final_showdown.json) — Wave 5.0 4-prompt showdown sweep (`161.99 tok/s` mean)
- [`wave5_final_coherent_4p.json`](wave5_final_coherent_4p.json) — Wave 5.0 Coherent Champion 4-prompt certification (`160.439 tok/s` mean)
- [`wave5_final_coherent_cert10.json`](wave5_final_coherent_cert10.json) — 10-trial `tech` stability certification (`10/10 PASS`)
- [`wave5_final_coherent_cert5.json`](wave5_final_coherent_cert5.json) — 5-trial `code` stability certification (`5/5 PASS`)
- [`wave5_coherent_ab_tl.json`](wave5_coherent_ab_tl.json) — `STRATA_OSP_COHERENT_FLAGS` isolation A/B (`@106` fix verified)
- [`pr8124_mtp_4arm_ab.json`](pr8124_mtp_4arm_ab.json) — Apples-to-apples PR `#8124` `--mtp` OSP A/B (`+11.35%`)
