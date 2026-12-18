# V9 results — 32-seed Lorenz catastrophe-rate test
# (2026-12-18, local only — v0.6.0 NOT shipped, gate failed)

Protocol pre-registered in `PROTOCOL_V9.md` before test seeds.
Americo approved running the code and chose the stronger test
first. Question: does blocked-CV (cv4) validation prevent
Lorenz catastrophes (test NRMSE > 1.0, V7 seed 152 style) at
matched 121-eval budget, on 32 fresh seeds 171-202?
Implementation `rust/examples/bench_v9.rs` (copy of bench_v8,
output tag only; seed-999 smoke identical to V8). Raw
`benchmarks/results_v9_lorenz.txt` (160 lines), stats
`benchmarks/stats_v9.py` -> `results_v9_stats.txt`, runner
`benchmarks/run_v9.sh` (restart-safe; one runtime restart
killed the first attempt after frozen, re-run skipped
completed lines). Lorenz wall ~2h00 on ~1.46 effective CPUs.

## Lorenz test NRMSE, seeds 171-202
| variant | mean | median | max | catastrophes >1.0 |
|---|---|---|---|---|
| frozen | 0.637 | 0.635 | 0.732 | 0/32 |
| (1+1)-ES single | **0.353** | **0.344** | 0.691 | 0/32 |
| (1+1)-ES cv4 | 0.375 | 0.418 | **0.571** | 0/32 |
| CMA-ES single | 0.410 | 0.423 | 0.573 | 0/32 |
| CMA-ES cv4 | 0.441 | 0.453 | 0.820 | 0/32 |

Paired wins: evo_cv4 vs evo 13/32 (p=0.38); cma_cv4 vs cma
14/32 (p=0.60); cma vs evo 7/32 (p=0.002); all perturbed
variants beat frozen 31-32/32. Per-seed table in
`results_v9_stats.txt`. Plain-validation means at selected
theta: evo 0.270, evo_cv4 0.329, cma 0.364, cma_cv4 0.402 —
cv4 selects theta with worse plain validation and, on these
seeds, worse test.

## Verdict against pre-registered ship gate: FAILED, do not ship
1. Catastrophes: cv4 did not increase them — but nothing
   catastrophised at all. **0/32 for every variant including
   frozen.** Across V8+V9 (42 seeds) still 0 catastrophes in
   every variant (pooled means: evo 0.351, evo_cv4 0.370,
   cma 0.412, cma_cv4 0.427, frozen 0.634). The V7 seed-152
   explosion (2.258) now looks like a rare tail event
   (<~1/42 at this budget/protocol), and catastrophe
   *prevention* remains unproven — there was nothing to
   prevent in 42 seeds.
2. Mean/max/median: **neither cv4 variant passes.** evo_cv4
   mean +6.3% and median +21% vs evo (max better, 0.571 vs
   0.691 — the one cv4 win: it trims evo's worst seed at a
   typical-case cost). cma_cv4 mean +7.7%, median +7.3%,
   max worse (0.820 vs 0.573, seed 182) vs cma. V8's
   CMA-cv4 improvement did not replicate on fresh seeds;
   it was a 10-seed fluctuation.
3. Sanity (NARMA/memory) not run: protocol runs it only if
   1+2 pass.
4. The cv4 library API drafted during the run was reverted;
   crate stays v0.5.0, 11/11 tests (12/12 with the drafted
   cv4 test before revert).

## What this means
- Plain (1+1)-ES single-segment remains the best Lorenz
  variant (mean 0.353, median 0.344) and the shipped v0.5.0
  recommendation stands unchanged. Lorenz still loses to
  V7 LSTM (0.196, different seeds, descriptive).
- Blocked-CV validation is **not** a stability fix at this
  budget: it costs typical-case performance for both
  optimisers and only trims evo's worst seed. Do not ship
  v0.6.0 on cv4; do not claim stability fixed.
- Next candidates if Lorenz is pursued: rolling-origin
  (forecasting-honest) multi-segment objective, larger
  budget for CMA (only 8 generations at 121 evals),
  per-task theta presets, real long series. Each needs its
  own pre-registered protocol; V9 seeds 171-202 are now
  spent for design purposes.
- No zeros-in-order claim; not a new kind of AI (v4 stands).
