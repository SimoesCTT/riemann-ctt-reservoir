# Measured results v2 — improved privately, 2026-12-17

**Not published anywhere.** Raw data: `benchmarks/results_v2.json`
(script `benchmarks/run_v2.py`, FSDD loader `benchmarks/fsdd.py`).

## What changed in the model

1. **Constant-Q damping** `radius = exp(-pi*f/Q)`, Q=5 (decay per cycle
   independent of frequency) instead of the legacy ad-hoc radius.
2. **Quadratic features**: `|z|^2` plus neighbour phase-coherence
   `Re(z_i * conj(z_{i+1}))` appended to the readout features.
3. **Alpha 0.03 -> 0.3** (field diffusion) for regression tasks.
4. **Audio input gain 4** (~sqrt(24), undoing the 1/sqrt(dim) weight
   scaling for 24-dim mel input).
5. New frequency variants for fair ablation: `gamma_log` (log-domain
   gamma map), `random_log` (uniform in log-f), `shuffled_log`.
   Model modes `osc_only` / `field_only`, field `substeps` (layers).
6. Ridge readout via one eigendecomposition (faster, same maths);
   batched spectral derivatives in the field step (~1.7x faster).

Config was tuned on seeds 0-2 only. **Headline numbers below use fresh
seeds 10-19** (10 seeds, mean ± 95% CI), so tuning seeds never appear
in the reported means.

## Headline: regression (NRMSE, lower better) + real audio (acc, higher better)

FSDD = Free Spoken Digit Dataset, real recorded speech, 6 speakers,
speaker-independent (2 held out, rotating), 1000 train / 500 test
utterances per seed, 24 log-mel bands, mean/std/last pooling.

| Variant | NARMA-10 | Mackey-Glass +10 | FSDD acc |
|---|---|---|---|
| **gamma (zeta zeros, linear map)** | 0.2376 ±0.019 | 0.0247 ±0.007 | 0.713 ±0.047 |
| gamma_log | 0.2521 | 0.0340 | 0.724 |
| log-spaced | 0.3043 | 0.0275 | 0.722 |
| random_log | 0.3131 | 0.0279 | 0.720 |
| shuffled (same gamma set, permuted) | **0.2132** | **0.0191** | **0.730** |
| shuffled_log | 0.2332 | 0.0282 | 0.726 |
| ESN baseline (384) | 0.3694 | 0.0817 | 0.724 |
| gamma, legacy config (v1) | 0.3335 | 0.0411 | — |
| log, legacy config (v1) | 0.3241 | 0.0337 | — |

Paired per-seed: gamma beats log and random_log on NARMA **10/10 seeds**
(mean diff -0.067 / -0.076) and beats ESN 10/10 on both regression
tasks. On Mackey-Glass gamma's edge over log/random is small (6/10).
On FSDD gamma is slightly *behind* log/random/shuffled/ESN (3-4/10
wins) — all variants cluster at 71-73%, speaker split dominates variance.

## Ablations (gamma, improved config, 10 seeds)

| Ablation | NARMA | Mackey | FSDD |
|---|---|---|---|
| full model | 0.2376 | 0.0247 | 0.713 |
| oscillators only (no field) | 0.3171 | 0.0925 | 0.670 |
| field only (no oscillators) | 0.5551 | 0.0253 | 0.659 |
| phase-scrambled audio | — | — | 0.150 |
| frame-order-shuffled audio | — | — | 0.581 |

Oscillators and field are synergistic: each alone is far worse on at
least one task; together they win everywhere. Phase scrambling
(magnitude spectrum preserved, phase destroyed) collapses audio to
near chance (15% vs 10% chance) — caveat: it also destroys the
temporal envelope, so this shows temporal/phase structure is essential,
not phase alone. Frame shuffling (order destroyed, frames intact)
drops 71% -> 58%: sequence order carries real information.

## Sweeps (tuning seeds 0-2, gamma vs log, improved config otherwise)

Alpha: gamma NARMA improves 0.305 (a=0.01) -> 0.249 (a=0.3), Mackey
0.029 -> 0.012; log is flat (~0.30 / 0.026). Alpha 0.6 overshoots gamma.
Substeps (field layers/input): 1 best for gamma; 2-4 degrade Mackey.
Zeros/resonators: 24 -> 128, gamma NARMA flat (~0.25), Mackey improves
0.017 -> 0.010; log also improves with count but stays behind gamma.
Full sweep rows in `results_v2.json`.

## Honest reading

1. **The improvement is real and large**: legacy gamma NARMA 0.334 ->
   0.238, Mackey 0.041 -> 0.025 on fresh seeds; now clearly ahead of
   log/random/ESN on regression (v1 was behind log).
2. **But the exact zero assignment is still not proven load-bearing.**
   Shuffled gamma — same frequency *set*, permuted assignment — beats
   ordered gamma on all three tasks. What the evidence supports: the
   *distribution* of gamma-derived frequencies (dense, irregular,
   high-frequency-weighted under the linear map) is a good resonator
   bank, better than log-spaced or log-random. It does not support
   "the zeros in order are special", and on real audio gamma does not
   beat the alternatives at all.
3. Why shuffled might win: input-weight phases are assigned by index
   (golden angle), so permutation changes which frequency gets which
   phase/forcing row — effectively another random draw that happened
   to land better. 10 seeds may not separate these; the gap
   (NARMA 0.213 vs 0.238) needs more seeds / phase-assignment controls.
4. Supported claim today: "spectral fluid-field reservoir with a
   gamma-distribution resonator bank beats log/random banks and a
   comparable ESN on NARMA-10/Mackey-Glass, matches them on real
   spoken digits (speaker-independent FSDD ~71-73%)."
   Not supported: "Riemann zeros in order make it better."

## Next, privately

- Phase-assignment control: randomise golden-angle phases per seed for
  gamma vs shuffled; 20+ seeds on the shuffled gap.
- Audio: alpha/gain per-task tuning was seed-0 only; try waveform-level
  input (phase-native) instead of mel magnitudes, which discard phase
  before the reservoir ever sees it — the architecture's claimed edge.
- Port to Rust/Kotlin on-device only after the above.
