# V8 results — multi-segment (blocked-CV) validation for Lorenz
# (2026-12-18, local only — nothing pushed/published/posted)

Protocol pre-registered in `PROTOCOL_V8.md` before test seeds,
with a compute-bound amendment declared before any
multi-segment result was seen. Question from V7: does a
stability-aware validation objective fix the Lorenz
validation-regime overfit (V7 evo seed 152: val 0.094 ->
test 2.258) at the same 121-eval budget?

Method in one line: cv4 objective = mean + 0.5*worst over 4
blocked folds of the pre-test region (each fold: ridge readout
trained on 3 blocks of 500, validated on the held block),
vs V7 single-segment objective, same theta (53 dims), same
budget, common random numbers per optimiser, fresh seeds
161-170. Lambda/K fixed a priori, never tuned.
**Reduction (stated plainly):** the ms5 ablation (5x100
worst-segment within validation) was dropped and the
NARMA/memory sanity check reduced to 4 seeds, because this
VM gives ~1.46 effective CPUs and the full plan would have
run ~75 min. Primary Lorenz comparison kept all 10 seeds.
Raw: `benchmarks/results_v8_lorenz.txt`,
`benchmarks/results_v8_sanity_{narma,memory}.txt`;
stats: `benchmarks/stats_v8.py` -> `results_v8_stats.txt`.
Implementation: `rust/examples/bench_v8.rs` (bench only, no
library API change, no version bump). Smoke checks on seed
999: single objective identical to V7 (NARMA val NRMSE
0.2466), ms5 segment-mean identity exact. `cargo test
--release`: 11/11.

## Lorenz test NRMSE, seeds 161-170 (plain V7 val mean in brackets)
| variant | mean | median | max | catastrophes >1.0 |
|---|---|---|---|---|
| frozen | 0.622 | 0.612 | 0.766 | 0/10 |
| (1+1)-ES single | **0.347** | **0.293** | 0.631 | 0/10 |
| (1+1)-ES cv4 | 0.354 | 0.312 | 0.638 | 0/10 |
| CMA-ES single | 0.421 | 0.420 | 0.640 | 0/10 |
| CMA-ES cv4 | 0.383 | 0.371 | **0.610** | 0/10 |

Paired wins: evo_cv4 vs evo 4/10 (p=0.75); cma_cv4 vs cma
7/10 (p=0.34); cma vs evo 2/10; all perturbed variants beat
frozen 9-10/10 (p<=0.021).

## Per-seed Lorenz test NRMSE
| seed | frozen | evo | evo_cv4 | cma | cma_cv4 |
|---|---|---|---|---|---|
| 161 | 0.605 | 0.194 | 0.198 | 0.437 | 0.321 |
| 162 | 0.567 | 0.189 | 0.175 | 0.226 | 0.286 |
| 163 | 0.766 | 0.552 | 0.638 | 0.640 | 0.610 |
| 164 | 0.624 | 0.454 | 0.444 | 0.361 | 0.392 |
| 165 | 0.598 | 0.327 | 0.284 | 0.363 | 0.397 |
| 166 | 0.686 | 0.496 | 0.510 | 0.540 | 0.536 |
| 167 | 0.562 | 0.218 | 0.341 | 0.415 | 0.374 |
| 168 | 0.620 | 0.259 | 0.271 | 0.484 | 0.368 |
| 169 | 0.567 | 0.146 | 0.197 | 0.321 | 0.215 |
| 170 | 0.625 | 0.631 | 0.479 | 0.425 | 0.334 |

## Sanity check (winner evo_cv4 vs evo, seeds 161-164, 4 seeds)
Winner by pre-registered rule (lowest Lorenz mean) is
evo_cv4, because the evo baseline was strong on these seeds.
- NARMA: cv4 mean 0.223 / median 0.183 vs single 0.226 /
  0.180 (0.989x mean, 1/4 paired wins, 0 catastrophes).
- Memory: cv4 mean 0.084 / median 0.083 vs single 0.084 /
  0.083 (0.997x mean, 2/4 wins, 0 catastrophes).
Passes the pre-registered no-regression criterion (mean
within +10% on both), but 4 seeds is a gross-regression
check only. Note cma_cv4 itself was not sanity-checked;
evo_cv4 sanity shows the cv4 objective does not wreck the
other tasks for evo, which is indirect evidence for CMA.

## Verdict against pre-registered criteria
**SUPPORTED — narrowly, and only for CMA-ES.** cma_cv4 meets
every SUPPORTED condition vs cma single: 0 catastrophes,
mean 0.383 <= 0.421 (-9%), median 0.371 <= 1.10x0.420
(-12%), max 0.610 <= 0.640. Sanity passes. So by the
protocol's ship rule, this is shippable.

Honest limits, stated as pre-declared:
- **Catastrophe prevention is untested by this run.** Neither
  baseline catastrophised on seeds 161-170 (worst 0.64), so
  there was nothing to prevent. V8 shows cv4 improves CMA's
  typical/worst Lorenz result; it does not show cv4 stops
  seed-152-style explosions. That needs many more seeds
  (rare-event rate) or a stress protocol.
- **evo_cv4 did not help evo**: mean +2%, median +7%, max
  slightly worse, 4/10 wins. Hill-climbing already exploits
  the single segment well on these seeds; the cv4 penalty
  mostly costs it. Seed 163 is the warning case: evo_cv4
  plain val 0.288 (vs evo 0.438) yet test 0.638 (vs 0.552) —
  blocked CV can still select a theta that generalises
  worse forward in time (folds train on future blocks;
  rolling-origin would be the forecasting-honest variant).
- Paired p-values are not significant (7/10, p=0.34); the
  SUPPORTED gate was mean/median/max/catastrophe by design,
  not significance. Effect size for CMA is consistent across
  mean/median/max but n=10.
- Lorenz still loses to V7's LSTM (0.196, different seeds,
  descriptive). Best V8 Lorenz mean is evo single 0.347.
  No zeros-in-order claim; not a new kind of AI (v4 stands).

## Ship as v0.6.0?
**Worth shipping as a modest, honestly-framed v0.6.0 only
if bundled with the library work**: expose the cv4 objective
in the crate API (currently bench-example only), add a test,
and frame it as "blocked-CV validation objective improves
CMA-ES Lorenz mean/median/worst-seed at matched budget;
no effect for (1+1)-ES; catastrophe prevention unproven".
Not worth a headline/store claim of "stability fixed".
If a release needs a stronger story, first run: (1) 30+
Lorenz seeds evo vs evo_cv4 to measure catastrophe rate,
(2) rolling-origin multi-segment variant, (3) cma_cv4
sanity on NARMA/memory at 10 seeds, (4) lambda sweep on
tuning seeds only. Each is ~20-60 min at this VM's speed.

Draft snippet (only if Americo approves a release):
"v0.6.0: blocked cross-validation objective for perturbation
learning. On Lorenz (10 fresh seeds, 121 evals), CMA-ES with
CV validation: mean NRMSE 0.383 vs 0.421 single-segment,
median 0.371 vs 0.420, worst seed 0.610 vs 0.640, no
catastrophic seeds. (1+1)-ES unchanged. NARMA/memory sanity
unchanged. Catastrophe-rate claim deliberately not made."

## Compute
Lorenz baselines 926 s wall, cv4 variants 1359 s, sanity
452+449 s (~53 min total bench wall on ~1.46 CPUs; cv4
objective ~0.73 s/eval vs single ~0.52 s, ridge refits).
One runtime restart killed the first batch at 17/50 lines;
deterministic re-run verified identical on overlapping
seeds before assembly.
