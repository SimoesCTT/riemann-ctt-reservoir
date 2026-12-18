# V12 protocol — ens4+lamsel confirmatory (fresh seeds)
# (written before running V12 test seeds, 2026-12-19)

Hypothesis source: V11 Stage A (seeds 301-320, frozen).
Both pre-registered V11 candidates FAILED the Stage A gate:
- lamsel: Lorenz mean ratio 1.022, max 0.997 vs baseline
  0.787, wins 7/20 — but NARMA 0.869x, Mackey 0.314x,
  memory 0.889x, wins 20/20 on all three. Fixed lambda=1e-3
  over-regularises the 528-dim readout on smooth tasks;
  chosen lambda hit the 1e-6 grid floor on Mackey/memory
  (20/20) and mostly on NARMA.
- ens4: consistent small gains everywhere (Lorenz 0.979x,
  wins 16/20, max trimmed) but Lorenz mean gain 2.1% did
  not meet the pre-registered 0.95x bar for 4x compute.
- ens4_lamsel (exploratory in V11, could not pass): best
  mean on all four tasks, Lorenz 0.953x / wins 15/20,
  NARMA 0.820x, Mackey 0.215x, memory 0.875x.
V11 gate verdict stands: nothing shipped, Stage B not run.
V12 promotes the exploratory combination to a pre-registered
candidate and tests it on fresh seeds. This is a new test,
not a regrade of V11.

## Candidate and baseline
Baseline: single_fixed exactly as V11 (single reservoir,
theta=0 Stage A, final ridge lambda=1e-3).
Candidate: ens4_lamsel — mean prediction of 4 reservoirs
(internal seeds seed, +10000, +20000, +30000, shared theta),
each final readout lambda-selected by validation tail
(`RidgeReadout::fit`). Implementation unchanged:
rust/examples/bench_v11.rs (all four variants computed;
only ens4_lamsel is gated, lamsel/ens4 reported for context).

## Stage A (frozen)
Lorenz, NARMA-10, Mackey-Glass, delay-15 memory; fresh seeds
321-340 inclusive (20/task). Same splits/final refit/test
NRMSE as V7-V11. Paired vs baseline on identical series.

## Stage A gate (identical bars to V11, pre-registered)
Pass iff ALL of:
- Lorenz mean <= 0.95x baseline, median <= baseline median,
  max <= baseline max, 0 catastrophes, wins >= 12/20;
- NARMA/Mackey/memory mean each <= 1.05x baseline,
  0 catastrophes on every task.

## Stage B (only if Stage A passes)
Evo confirmatory exactly as PROTOCOL_V11 Stage B but fresh
seeds 341-350, Lorenz + NARMA + memory, candidate applied
only at final readout (ens4 members share learned theta).
Pass iff Lorenz mean <= baseline, median <= 1.10x, max <=
baseline max, 0 catastrophes; NARMA/memory mean <= 1.10x.
Ship discussion only if Stage A AND Stage B pass; any ship
is a local library change + tests, no push/publish without
Americo's explicit approval.

## Claims discipline
As V11: no zeros-in-order, no new-kind-of-AI, no
stability-fixed language. If V12 fails, ens4_lamsel joins
the negative results and the V11 lamsel smooth-task gains
remain a documented observation, not a shipped claim.
Note for a possible V13 (not tested here): lambda grid
floor 1e-6 was binding; extending the grid downward is a
separate hypothesis needing its own fresh seeds.
