# Measured results — 2026-12-17 prototype run

Protocol: 3 seeds (0,1,2), same ridge readout for every model (lambda chosen
on a validation tail of the training set). Regression: 2,500 train /
1,000 test after 200 washout, NRMSE (lower is better). Synthetic digits:
300 train / 150 test sequences, accuracy (higher is better). Raw data:
`benchmarks/results.json`. Full run: 773.7 s on this VM.

| Variant | NARMA-10 NRMSE | Mackey-Glass +10 NRMSE | Synth. digits acc |
|---|---|---|---|
| **gamma (zeta zeros)** | 0.3432 | 0.0328 | **1.000** |
| log-spaced | **0.3249** | **0.0304** | 0.993 |
| random | 0.3401 | 0.0358 | **1.000** |
| shuffled gamma | 0.3377 | 0.0326 | **1.000** |
| ESN baseline (384 units) | 0.4025 | 0.0599 | 0.991 |

Per-seed values are in `benchmarks/results.json`.

## Honest reading

1. **The reservoir architecture works.** Every CTT variant beats the classic
   ESN baseline on both regression tasks (NARMA ~0.32–0.34 vs 0.40;
   Mackey-Glass ~0.030–0.036 vs 0.060, roughly 2x better).
2. **The zeta zeros are not yet proven load-bearing.** Gamma does not beat
   log-spaced frequencies on either regression task (log is best on both),
   and shuffled gamma is statistically indistinguishable from gamma at
   3 seeds. Gamma ties for best on synthetic digits, but that task is at
   ceiling (three variants at 100%) and synthetic — it cannot discriminate.
3. Seed variance is large (NARMA gamma: 0.28–0.38). More seeds and harder,
   phase-sensitive tasks (real audio, vibration, ECG) are needed before
   any claim about the zeros specifically.
4. What *is* supported today: "spectral fluid-field reservoir with a
   deterministic resonator bank beats a comparable ESN on NARMA-10 and
   Mackey-Glass in our prototype." What is *not* supported: "Riemann zeros
   make it better." Public copy must use the first claim only, until a
   harder ablation says otherwise.

## Next experiments (in order)
- Harder audio: real spoken digits (FSDD) with noise; phase-scrambling
  ablation (destroy phase, keep magnitude) to test phase-nativeness.
- Sweep alpha, grid (6^3/8^3), resonators (24/64/128 zeros), forcing gain.
- 10+ seeds; report confidence intervals.
- Field-off ablation (oscillators only) and oscillators-off (field only)
  to attribute the win over ESN.
- Port winner to Rust/Kotlin on-device; live mic demo.
