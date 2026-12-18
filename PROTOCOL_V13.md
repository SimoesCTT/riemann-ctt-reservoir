# V13 protocol — median-aggregated ens4+lamsel (fresh seeds)
# (written before running V13 test seeds, 2026-12-19)

Hypothesis source: V11 (seeds 301-320) + V12 (seeds 321-340),
both frozen, both gate FAIL, nothing shipped.
- V12 ens4_lamsel: Lorenz mean 0.569 vs baseline 0.628
  (0.907x), median 0.574 vs 0.627, wins 18/20 (p=0.0004),
  NARMA 0.843x, Mackey 0.252x, memory 0.889x, wins
  19-20/20 — but Lorenz max 0.6900 vs baseline max 0.6894
  failed the pre-registered max<=baseline bar by 0.0006.
- Pattern across V11+V12: lamsel alone improves smooth
  tasks hugely (Mackey ~0.32x, wins 20/20 twice) but its
  Lorenz tail is worse than baseline both times
  (max 0.997/0.854 vs 0.787/0.689); ens4 mean-aggregation
  mostly tames that tail (ens4_lamsel max 0.815/0.690)
  but a single exploding member can still drag the mean.
V13 tests the direct fix for that failure mode: aggregate
the 4 members by per-timestep MEDIAN instead of mean, so
one exploding member cannot move the prediction. This is
a new candidate on fresh seeds, not a regrade of V12;
the V12 gate verdict stands.

## Candidate and baseline
Baseline: single_fixed exactly as V11/V12.
Candidate: ens4_lamsel_median — 4 reservoirs (internal
seeds seed, +10000, +20000, +30000, shared theta), each
final readout lambda-selected (`RidgeReadout::fit`),
per-timestep median of the 4 predictions (mean of middle
two). ens4_median (fixed lambda) computed exploratory only.
Implementation: bench_v11.rs variants() extended with the
two median variants; existing variant values must be
unchanged (seed-999 smoke identity vs V11 smoke).

## Stage A (frozen)
Lorenz, NARMA-10, Mackey-Glass, delay-15 memory; fresh
seeds 341-360 inclusive (20/task). Same splits/final
refit/test NRMSE, paired vs baseline.

## Stage A gate (identical bars to V11/V12)
Pass iff ALL of:
- Lorenz mean <= 0.95x baseline, median <= baseline
  median, max <= baseline max, 0 catastrophes, wins >=12/20;
- NARMA/Mackey/memory mean each <= 1.05x baseline,
  0 catastrophes on every task.

## Stage B (only if Stage A passes)
Evo confirmatory as PROTOCOL_V11 Stage B, fresh seeds
361-370, Lorenz + NARMA + memory, candidate at final
readout only (members share learned theta). Pass iff
Lorenz mean <= baseline, median <= 1.10x, max <= baseline
max, 0 catastrophes; NARMA/memory mean <= 1.10x.
Ship discussion only if Stage A AND Stage B pass; any
ship is local library change + tests, no push/publish
without Americo's explicit approval.

## Claims discipline
As V11/V12. If V13 fails, median aggregation joins the
negative results; do not iterate aggregation variants on
fresh seeds indefinitely — next step then is a decision
for Americo (accept ens4_lamsel mean-aggregation on pooled
evidence with a revised, explicitly-approved gate, or
move to larger CMA budget / real long series).
