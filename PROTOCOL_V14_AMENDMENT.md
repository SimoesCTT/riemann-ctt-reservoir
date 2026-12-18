# V14 amendment — non-finite task series (2026-12-19)
# Written after Stage A run, BEFORE replacement seed or Stage B.

Stage A NARMA seed 379 crashed bench_v11 (median sort
unwrap on NaN). Diagnostic rerun (bench_v14_diag.rs,
identical except total_cmp sort) shows ALL variants
including baseline single_fixed are NaN on seed 379.
Cause is pre-model: the NARMA-10 target series itself
diverges — y first non-finite at t=1012 of 3200, 2188
non-finite targets, inputs all finite (seeds 378/380
fully finite, max |y| < 1). No variant can score on a
non-finite target; this is an invalid task instance,
not a candidate catastrophe.

Amendment (variant-blind, based only on series
finiteness):
- A (task, seed) whose input or target series contains
  any non-finite value is excluded and replaced by the
  next untouched seed for that task, checked finite
  before any model run on it.
- Stage A NARMA: seed 379 excluded, replaced by seed
  381 (next integer; finiteness checked first).
- Stage B seeds shift to 382-391 inclusive to stay
  untouched; same finiteness rule, replacements from
  392 upward if needed, checked before evo runs.
- Remaining runs use bench_v14_diag.rs (total_cmp) so a
  non-finite prediction reports NaN instead of crashing;
  arithmetic for finite values is identical to bench_v11.
- Gate bars unchanged. If the replacement seed or any
  Stage B seed produces a candidate catastrophe on a
  finite series, the gate fails as written.
Raw invalid rows kept in
benchmarks/results_v14_frozen_narma_seed379.invalid.
