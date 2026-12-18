# V10 results — rolling-origin validation objective
# (2026-12-18 daily run, local only — nothing shipped/pushed)

Protocol pre-registered in `PROTOCOL_V10.md` before test seeds.
Question: does a forecasting-honest rolling-origin objective
(expanding-window forward folds, mean + 0.5*worst, same lambda
as cv4) succeed where blocked-CV failed in V9? Implementation
`rust/examples/bench_v10.rs` (copy of bench_v9 + Ro mode;
seed-999 smoke: single objective identical to V8/V9, NARMA
0.2466). Raw `benchmarks/results_v10_{lorenz,narma,memory}.txt`,
stats `benchmarks/stats_v10.py` -> `results_v10_stats.txt`.
Runner `benchmarks/run_v10.sh` (restart-safe; one runtime
restart killed the memory sanity mid-block, re-run skipped
completed lines, deterministic values). `cargo test --release`
11/11. Crate stays v0.5.0; no library API change.

## Lorenz test NRMSE, fresh seeds 213-222, budget 121
| variant | mean | median | max | catastrophes >1.0 |
|---|---|---|---|---|
| frozen | 0.623 | 0.631 | 0.708 | 0/10 |
| (1+1)-ES single | 0.349 | 0.303 | 0.663 | 0/10 |
| (1+1)-ES rolling-origin | **0.309** | 0.305 | **0.447** | 0/10 |
| CMA-ES single | 0.412 | 0.416 | 0.588 | 0/10 |
| CMA-ES rolling-origin | 0.433 | 0.449 | 0.513 | 0/10 |

Paired wins: evo_ro vs evo 5/10 (p=1.0, mean diff -0.040 —
the gain is worst-seed trimming, seed 218: 0.663 -> 0.447,
not typical-case); cma_ro vs cma 7/10 (p=0.34, mean diff
+0.021 — wins more seeds but loses bigger); both evo variants
beat frozen 10/10. Per-seed table in `results_v10_stats.txt`.

Gate (pre-registered): **evo_ro SUPPORTED on Lorenz** (mean
0.309 <= 0.349, median 0.305 <= 1.10x0.303, max 0.447 <=
0.663, 0 catastrophes). cma_ro fails (mean and median worse).

## Sanity (evo_ro vs evo11, fresh seeds 223-232, budget 121)
| task | evo11 mean/med/max | evo_ro mean/med/max | ratio | wins |
|---|---|---|---|---|
| NARMA-10 | 0.181/0.167/0.292 | 0.183/0.180/0.244 | 1.015x | 4/10 |
| delay-15 memory | 0.073/0.076/0.087 | 0.089/0.088/0.113 | **1.214x** | **1/10** |

**Sanity FAILS on memory**: evo_ro mean is 21% worse, beyond
the pre-registered 1.10x bound, losing 9/10 paired seeds. No
catastrophes anywhere. NARMA passes (1.015x, worst seed
trimmed 0.292 -> 0.244, same pattern as Lorenz).

## Verdict
- Rolling-origin is **not** a general validation fix. For
  (1+1)-ES it trims worst-seed Lorenz/NARMA outcomes at no
  typical-case cost, but it systematically hurts the memory
  task. Plausible mechanism: folds 1-2 train the readout on
  500/1000 rows, so the objective rewards theta whose features
  are learnable from little data / early regime — a bias that
  helps chaotic forecasting tails and hurts precise delay
  recall. Not proven; stated as hypothesis only.
- Per protocol, a 10-seed Lorenz pass alone never shipped;
  with sanity failed, there is no v0.6.0 candidate. Plain
  single-segment (1+1)-ES remains the shipped recommendation,
  unchanged. Claim wording unchanged: gamma distribution,
  not zeros-in-order; not a new kind of AI; Lorenz still
  trails V7 LSTM (0.196, different seeds, descriptive).
- Catastrophe count across V8+V9+V10: still 0 in every
  variant (52 Lorenz seeds); prevention remains unproven —
  there is still nothing to prevent at this budget.
- Next candidates (each needs pre-registration; seeds
  213-232 now spent for design): (1) per-task objective
  presets (ro for Lorenz-like forecasting only, single for
  memory) — but that is post-hoc task selection and needs a
  task-class rule stated before test seeds; (2) larger CMA
  budget; (3) real long series; (4) lambda/fold-weight sweep
  on tuning seeds only. Do not re-run ro on fresh Lorenz
  seeds hoping to overturn the memory result.
