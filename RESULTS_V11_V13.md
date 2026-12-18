# V11-V13 results — readout-side variance reduction
# (2026-12-19, local only — nothing shipped/pushed, crate v0.5.0)

Three pre-registered frozen-theta tests, 20 fresh seeds x
4 tasks each (Lorenz/NARMA/Mackey/memory), paired vs shipped
baseline `single_fixed` (single reservoir, final ridge
lambda=1e-3). Protocols PROTOCOL_V11/V12/V13.md written
before each seed set. Implementation
`rust/examples/bench_v11.rs`; raw
`benchmarks/results_v1{1,2,3}_frozen_*.txt`, stats
`benchmarks/stats_v11.py` -> `results_v1{1,2,3}_stats.txt`.
Seed-999 smoke identity: single_fixed matches V10 frozen
path exactly (0.638089). `cargo test --release` 11/11.
No library API change.

## What was tested
- V11 (seeds 301-320): `lamsel` (final readout lambda by
  validation tail, existing `RidgeReadout::fit`) and `ens4`
  (mean prediction, 4 internal-seed reservoirs).
- V12 (seeds 321-340): `ens4_lamsel` promoted from V11
  exploratory to pre-registered candidate.
- V13 (seeds 341-360): `ens4_lamsel_median` (per-timestep
  median aggregation, aimed at lamsel's Lorenz tail).
Gate (identical all three): Lorenz mean <=0.95x baseline,
median <= baseline, max <= baseline max, wins >=12/20,
0 catastrophes; other-task means <=1.05x. Stage B evo
confirmatory only on a Stage A pass.

## Gate verdicts: FAIL, FAIL, FAIL — no ship
- V11 lamsel: Lorenz 1.022x mean, max 0.997 vs 0.787,
  wins 7/20. V11 ens4: Lorenz 0.979x (bar 0.95x), wins
  16/20, max trimmed. Both fail.
- V12 ens4_lamsel: Lorenz mean 0.569 vs 0.628 (0.907x),
  median 0.574 vs 0.627, wins 18/20 (p=0.0004), NARMA
  0.843x, Mackey 0.252x, memory 0.889x — failed only
  max: 0.6900 vs baseline 0.6894 (+0.0006).
- V13 ens4_lamsel_median: Lorenz mean 0.591 vs 0.628
  (0.941x), wins 16/20, other tasks 0.849/0.240/0.889x —
  failed max: 0.977 vs 0.919. Median aggregation was
  worse than mean on Lorenz (V13 ens4_lamsel mean-agg:
  0.586 mean, 0.926 max, also above baseline max).
Stage B was not run in any round (protocol). No v0.6.0.

## Pooled descriptive (60 seeds/task, V11+V12+V13)
| variant | Lorenz | NARMA | Mackey | Memory |
|---|---|---|---|---|
| single_fixed | 0.639 | 0.255 | 0.069 | 0.429 |
| lamsel | 0.665 | 0.227 | 0.022 | 0.386 |
| ens4 | 0.626 | 0.250 | 0.059 | 0.426 |
| ens4_lamsel | **0.595** | **0.213** | **0.016** | **0.379** |
Mean ratios ens4_lamsel: Lorenz 0.931x (wins 49/60),
NARMA 0.836x (59/60), Mackey 0.237x (60/60), memory
0.884x (60/60); 0 catastrophes in 240 task-seeds.
But pooled Lorenz max 0.926 > baseline 0.919, which is
exactly the pre-registered bar it keeps failing.

## Findings that stand regardless of gate
1. Fixed lambda=1e-3 badly over-regularises the 528-dim
   readout on smooth tasks. Lamsel alone: Mackey 0.312x,
   wins 60/60, chosen lambda at the 1e-6 grid floor
   60/60; memory 0.899x wins 60/60; NARMA 0.889x.
   Mackey lamsel frozen (0.022) beats V7 evo (0.034,
   different seeds, descriptive) — readout lambda was a
   bigger lever than theta perturbation on Mackey.
2. Lamsel alone is dangerous on Lorenz: mean 1.040x,
   3/60 catastrophes (all in V13 seeds, max 1.615),
   wins 26/60. Ensembling tames it: ens4_lamsel
   0/60 catastrophes, Lorenz wins 49/60.
3. Ens4 alone is a consistent small win (all tasks
   0.85-0.99x, wins 45-54/60) at 4x compute — real but
   below the materiality bar set for that cost.
4. Median aggregation does not fix the Lorenz tail;
   mean aggregation is better. Do not iterate further
   aggregation variants seed-set by seed-set.

## Decision needed (Americo)
The max<=baseline-max bar is a single-seed statistic;
ens4_lamsel failed it by +0.0006 (V12) and +0.007 pooled
while winning 49/60 Lorenz seeds and every smooth task
decisively. Options: (a) explicitly approve a revised
gate (e.g. max <=1.05x baseline max, or 90th-percentile
bar) and run Stage B evo confirmatory on fresh seeds
361-370 before any ship; (b) keep the bar and drop
ens4_lamsel; (c) move on to larger CMA budget / real
long series. Until Americo chooses, plain single/fixed-
lambda remains the shipped recommendation, claim wording
unchanged (gamma distribution, not zeros-in-order; not a
new kind of AI; Lorenz still trails V7 LSTM 0.196
descriptive). Seeds 301-360 now spent for design.
