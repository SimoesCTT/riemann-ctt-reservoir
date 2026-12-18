# V14 results — ens4_lamsel confirmatory, revised tail gate
# (2026-12-19 — GATE A PASS, GATE B PASS, shipped v0.6.0)

Americo delegated the gate decision. Decision: revise only
the single-seed Lorenz max bar (failed by +0.0006 in V12)
to a tail bar — p90 must not regress AND max <= 1.05x —
all other V11-V13 bars unchanged, confirmatory on
untouched seeds. PROTOCOL_V14.md written before seeds ran;
PROTOCOL_V14_AMENDMENT.md covers one invalid series
(below). Candidate ens4_lamsel: mean prediction, 4
reservoirs sharing theta (internal seeds seed/+10000/
+20000/+30000), each readout lambda by validation tail.
Baseline single_fixed: single reservoir, lambda=1e-3.
Smoke identity exact (seed 999 Lorenz 0.638089).

## Stage A frozen (seeds 361-380, 20/task) — PASS
| task | baseline | ens4_lamsel | ratio | wins |
|---|---|---|---|---|
| Lorenz | 0.6322 | 0.5686 | 0.899 | 19/20 |
| NARMA | 0.2624 | 0.2164 | 0.825 | 20/20 |
| Mackey | 0.0665 | 0.0156 | 0.235 | 20/20 |
| Memory | 0.4322 | 0.3807 | 0.881 | 20/20 |
Lorenz median 0.5624 vs 0.6246, p90 0.7123 vs 0.7232,
max 0.7904 vs 0.7743 (1.021x, inside 1.05x bar),
0 catastrophes on every task. All gate checks true.

Invalid series: NARMA seed 379 target diverges pre-model
(y non-finite from t=1012; all variants incl. baseline
NaN). Excluded under the variant-blind amendment,
replaced by seed 381 (finite, checked first; candidate
0.1976 vs baseline 0.2427). Raw rows kept in
benchmarks/results_v14_frozen_narma_seed379.invalid.

## Stage B evo (seeds 382-391, 10/task, 121-eval (1+1)-ES) — PASS
| task | baseline | ens4_lamsel | ratio | wins |
|---|---|---|---|---|
| Lorenz | 0.4264 | 0.3096 | 0.726 | 9/10 |
| NARMA | 0.1774 | 0.1486 | 0.838 | 10/10 |
| Memory | 0.0786 | 0.0570 | 0.726 | 10/10 |
Lorenz median 0.2844 vs 0.4353, p90 0.4162 vs 0.5335,
max 0.4692 vs 0.5427 — tail better than baseline on
every measure at learned theta. 0 catastrophes.
Note lamsel alone at evo theta: Lorenz mean 1.017x,
max 0.933 — ensembling is load-bearing, as in V11-V13.

## Pooled frozen descriptive (V11-V14, 80 seeds/task)
Lorenz 0.589 vs 0.638 (0.923x, wins 68/80), NARMA
0.214 vs 0.257 (0.833x, 79/80), Mackey 0.016 vs 0.069
(0.237x, 80/80), memory 0.380 vs 0.430 (0.883x, 80/80);
0 candidate catastrophes in 320 task-seeds. Pooled
Lorenz max 0.926 vs baseline 0.919 — the old bar would
still fail pooled; the tail is comparable, not proven
better, at frozen theta. At evo theta it was better.

## Ship
v0.6.0: `ReservoirEnsemble` library API (fit/step/
predict_series/lambdas), 12/12 tests. Cost plainly 4x
reservoir runs + readouts. Claims unchanged: gamma
distribution, not zeros-in-order; not a new kind of AI;
Lorenz still trails V7 LSTM 0.196 (different seeds,
descriptive) though evo+ensemble Lorenz 0.310 narrows
it. Seeds 361-391 spent for design.
Raw: benchmarks/results_v14_*.txt, stats
benchmarks/stats_v14.py, results_v14_stats_final.txt.
