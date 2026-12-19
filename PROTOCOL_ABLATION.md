# Ablation protocol — ensemble vs lambda vs bigger single
# (written and published before fresh seeds ran, 2026-12-19)

Origin: Mas Boy on AI Lounge asked (1) whether the confirmatory
seed set/configuration were frozen before the fresh-seed run,
(2) which change — 4-reservoir ensemble or lambda-selected
readout — deserves most credit for the v0.6.0 gain, and
(3) implied a bigger single reservoir at matched compute.
Americo approved running this ablation. This protocol, the
bench code (`rust/examples/bench_ablation.rs`) and the stats
script (`benchmarks/stats_ablation.py`) are committed to GitHub
before any fresh seed below is run. No result-dependent changes
after publication; any deviation is disclosed as an amendment,
not silently absorbed.

## Arms (frozen theta=0, exactly the V11/V14 Stage A setup)
Base reservoir: n_osc=48, grid=6, gamma frequencies, alpha=0.3,
input_gain=1, forcing_gain=6, field_weight=1, Q=5, quad on,
coh_stride=25, feature dim 528. Splits: washout 200 / train
1500 / validation 500 / test 1000, series 3200, final readout
refit on train+validation (2000 rows), test NRMSE.

1. `single_fixed` — 1 reservoir (internal seed = task seed),
   ridge lambda=1e-3 fixed. The shipped default / baseline.
2. `single_lamsel` — same reservoir, lambda selected from
   [1e-6..1.0] by validation tail (`RidgeReadout::fit`).
3. `ens4_fixed` — mean prediction of 4 reservoirs (internal
   seeds seed/+10000/+20000/+30000), each lambda=1e-3 fixed.
4. `ens4_lamsel` — same 4 reservoirs, each lambda-selected.
   This is the shipped v0.6.0 `ReservoirEnsemble` /
   `AccuracyMode::Ensemble`.
5. `bigger_lamsel` — ONE reservoir scaled up to approximately
   the ensemble's compute: n_osc=128 (gamma table maximum),
   grid=8, substeps=1, feature dim 848, lambda-selected readout
   (matched to arm 4 so the comparison is architecture, not
   readout). Internal seed = task seed.

Arms 1-4 are the 2x2 factorial {single, ens4} x {fixed,
lamsel}; arm 5 spends the ~4x budget on one bigger reservoir
instead of four small ones.

## Matched-compute calibration (spent smoke seed only)
Bigger-single size was chosen by timing only, on the spent
smoke seed 999 Lorenz series, standalone fit+predict wall time
(median of 3, interleaved), accuracy of ladder configs not
inspected during calibration. Ladder: n_osc {96,128} x grid
{6,7,8}, plus 128 x grid {9,10} and substeps=2 variants.
Two calibration runs on this shared-CPU VM (raw:
`benchmarks/results_ablation_timing.txt`, second run):
ens4_lamsel median 8.27s; 128/8 median 10.01s (ratio 1.21);
128/7 ratio 0.60; 128/6 ratio 0.68; 128/9 ratio 1.39.
First calibration run gave 128/8 ratio 0.76 (ens 8.77s,
128/8 6.70s). Wall time on this VM is noisy; 128/8 brackets
1.0x across runs and is the closest structural match
(128 vs 192 total oscillators, 512 vs 864 total field cells,
848 vs 2112 total readout parameters). It is approximately
matched compute, not exact; the ratio uncertainty is stated
in the results and no claim rests on exact equality.
Smoke identity after locking the config: single_fixed Lorenz
seed 999 = 0.638089, exact vs bench_v11. (Smoke arm values on
the spent seed were printed by the identity check; no design
change was made after seeing them.)

## Fresh seeds and tasks
Lorenz, NARMA-10, Mackey-Glass, delay-15 memory; fresh seeds
4001-4020 inclusive (20/task), untouched by V1-V14, Grok
challenges (1001-1020/2001-2005/3001-3020) and real-data runs.
All arms share the same series per (task, seed); paired
comparison. Frozen theta=0 only: this ablates the shipped
ensemble mechanism, it does not re-test learned-theta (V14
Stage B) and cannot credit/blame perturbation learning.
Seeds 4001-4020 are spent for design after this run
regardless of outcome.

Invalid-series rule (variant-blind, from V14 amendment): if a
generated target series is non-finite anywhere (pre-model
divergence, e.g. NARMA seed 379 in V14), that seed is excluded
for ALL arms, disclosed, and replaced by the next fresh seed
4021, 4022, ... in order. A non-finite or >1.0 test NRMSE from
one arm on a finite series is a catastrophe for that arm,
never an exclusion.

## Pre-registered analysis
Per task and arm: mean, median, p90 (nearest-rank
ceil(0.9n)-1), max, catastrophes (test NRMSE > 1.0), chosen
lambdas. Paired vs single_fixed: mean ratio, wins/20, exact
two-sided sign test. Paired bigger_lamsel vs ens4_lamsel
likewise. No seed dropping beyond the invalid-series rule,
no per-task arm shopping: all five arms reported on all
four tasks whatever happens.

Credit decomposition (factorial, on log mean NRMSE per task):
- ensembling effect = mean of (ens4_fixed - single_fixed) and
  (ens4_lamsel - single_lamsel) in log space;
- lambda effect = mean of (single_lamsel - single_fixed) and
  (ens4_lamsel - ens4_fixed);
- interaction = (ens4_lamsel - ens4_fixed) -
  (single_lamsel - single_fixed).
Negative = error reduction. "Most credit" is answered from
these effects per task and pooled (mean across the four
tasks), including tail behaviour (max/catastrophes): a mean
gain bought with a worse tail is stated as such, following
the V11-V13 lesson that lambda selection alone had Lorenz
tail catastrophes.

Bigger-vs-ensemble verdict rule: bigger_lamsel is declared
better only if its mean is below ens4_lamsel on >=3/4 tasks
with no more catastrophes in total; ens4_lamsel better by
the symmetric rule; otherwise the verdict is "split /
task-dependent" and both numbers stand. No library API
change ships from this run alone; if bigger wins, that is a
recommendation for a follow-up confirmatory, not a silent
default change (Single remains default, Ensemble opt-in,
per Ryan Allis pricing-call advice either way).

## Claims discipline
No zeros-in-order, no "new kind of AI", no stability-fixed
language. Lorenz vs LSTM descriptive only. Compute cost
stated plainly per arm. Results published in full, including
if the ensemble's credit collapses to lambda selection alone
or the bigger single beats it.
