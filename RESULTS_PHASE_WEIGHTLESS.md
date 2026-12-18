# Results — phase coefficients as a weightless readout head
# (2026-12-18, local only — gate FAILED, no release/store/AI Lounge update)

Protocol pre-registered in `PROTOCOL_PHASE_WEIGHTLESS.md` (incl.
seed-999 amendment declared before test seeds). Question: can phase
angles alone, at fixed equal magnitude, replace the trained ridge
readout weights — a "weightless" task head (48 angles + scale + bias;
24 bytes at 4 bits/angle vs ~12.7 KB for the 528-feature ridge head)?
This is distinct from V6 phase-only coupling offsets, which theory
and measurement already showed do nothing because a retrained linear
readout undoes phase rotation; here readout magnitudes are frozen so
phases must do the work. Implementation `rust/examples/bench_phase.rs`
(exact alternating coordinate descent, zero + 8 random restarts),
raw `benchmarks/results_phase_weightless.txt` (640 lines = 16 variants
x 4 tasks x 10 fresh seeds 233-242), stats
`benchmarks/stats_phase.py` -> `results_phase_weightless_stats.txt`.
Splits as V7 final: fit rows 0..2000, test 2000..3000.

## Test NRMSE mean (median in stats file)
| variant | NARMA | Mackey | Lorenz | Memory |
|---|---|---|---|---|
| frozen_full (v0.2/v0.5 head) | **0.252** | **0.059** | 0.625 | **0.434** |
| osc_ridge (96 w) | 0.413 | 0.276 | 1.024 | 0.437 |
| re_ridge (48 w) | 0.489 | 0.411 | 1.017 | 0.596 |
| phase_random control | 0.926 | 0.756 | 1.003 | 0.996 |
| phase_raw (48 phases) | 0.663 | 0.754 | 1.006 | 0.697 |
| phase_unit (phasors only) | 0.827 | 0.816 | 1.014 | 0.842 |
| phase_std (+stored stats) | 0.511 | 0.535 | 1.008 | 0.621 |
| phase_raw_q4 (24 bytes) | 0.593 | 0.649 | 1.009 | 0.666 |
| phase_unit_all (216 phases) | 0.668 | 0.598 | 0.854 | 0.867 |
| sign96 (1-bit w) | 0.579 | 0.579 | 1.005 | 0.747 |
| phase_freqcodebook | 0.571 | 0.722 | 1.006 | 0.667 |
| phase_sel_es (greedy subset) | 0.614 | 0.622 | 1.009 | 0.702 |
| phase_pool_sel_es (greedy phasor pool) | 0.719 | 0.617 | **0.568** | 0.824 |
| w4_96 (4-bit w control) | 0.445 | 0.410 | 1.017 | 0.518 |

## Verdict against pre-registered tiers: FAILED (neither STRONG nor USEFUL)
- Best phase variant per task vs frozen_full: NARMA 2.03x (phase_std,
  which stores standardisation stats), Mackey 8.99x, Lorenz 0.91x
  (pool_sel_es), memory 1.43x. USEFUL required <=2x frozen AND
  <=1.5x osc_ridge on >=3/4 tasks; no phase variant is close on
  Mackey, and phase_raw is 1.6-2.7x osc_ridge where osc_ridge works
  at all. STRONG (<=1.25x on >=3/4) is not approached.
- Phase learning itself is real but weak: phase_raw beats
  phase_random 10/10 paired on NARMA and memory (p=0.002), but only
  6/10 Mackey and 2/10 Lorenz — on those tasks oscillator phases
  carry almost no usable signal at equal magnitude.
- Quantisation is not the bottleneck: q4 (24 bytes) is *better* than
  continuous phase_raw on NARMA/Mackey/memory (discrete polish escapes
  local optima / regularises), satisfying the 1.10x quantised rule —
  but at a failed tier, so no "24-byte head" claim is made.
- Plain weight quantisation beats phase storage: w4_96 (48 bytes +
  stats) beats every phase variant on NARMA, Mackey and memory.
  The information in a readout head is mostly amplitude dynamic
  range — which oscillators to emphasise and which to suppress —
  and equal-magnitude phases cannot express suppression. That, not
  optimiser quality, is the structural limit (ridge-phase init,
  frequency codebook magnitudes and greedy subsets were all tried on
  seed 999 / in-protocol and none closes the gap).

## The one striking exception — not cherry-picked into a claim
phase_pool_sel_es (greedy selection over 251 alive unit phasors:
oscillator + coherence pairs + field modes, early-stopped m<=32)
beats frozen_full on Lorenz: 0.568 vs 0.625 mean, 9/10 paired
(p=0.022), zero catastrophes, while every oscillator-only head is
~1.01 (no signal). Field-mode phasors clearly carry Lorenz z, and
greedy selection + equal magnitudes regularises where 528-feature
ridge overfits. But the same variant is 2.9x/10.4x/1.9x frozen_full
on the other three tasks, it was one of 16 variants x 4 tasks
(p uncorrected), and selection over 251 candidates on 2000 rows can
overfit. It is a follow-up candidate for field-heavy tasks with its
own pre-registered protocol (e.g. Lorenz-only, fresh seeds, matched
greedy-ridge-selection control to separate selection from phase),
not evidence that phase coefficients are the key to weightless
models in general.

## What this means
- Phase coefficients are **not** the key to a weightless readout on
  these tasks. Do not ship a phase head, do not use "weightless"
  language in store/AI Lounge copy. v0.5.0 stands unchanged.
- If head compression is ever needed, quantised weights (w4-style)
  are the measured better route; a full-feature w4 head (264 bytes)
  is the obvious untested variant, not phase storage.
- v0.3's phase front-end remains what it was (audio representation,
  partial); this test was a readout head, a different claim, now also
  measured negative. No zeros-in-order, no new-kind-of-AI language.
