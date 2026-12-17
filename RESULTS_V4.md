# V4 confirmatory results — Rust, fresh seeds 81–110, 2026-12-18

Protocol pre-registered in `PROTOCOL_V4.md` before running. Raw:
`benchmarks/results_v4_reg.txt` (1,200 jobs), `results_v4_aud.txt`
(120 jobs), stats `benchmarks/stats_v4.py`. NRMSE lower better,
mean ± 95% CI, 30 seeds, paired sign tests.

| Variant | NARMA-10 | Mackey+10 | Lorenz x→z+5 | Delay-15 memory |
|---|---|---|---|---|
| **gamma coh_stride=25** | **0.2120±0.0112** | **0.0214±0.0036** | **0.5720±0.0351** | **0.3820±0.0068** |
| gamma stride 1 (v0.1) | 0.2281±0.0105 | 0.0230±0.0039 | 0.6178±0.0330 | 0.3824±0.0068 |
| gamma stride 24 | 0.2252±0.0108 | 0.0225±0.0038 | 0.6044±0.0355 | 0.3811±0.0069 |
| shuffled gamma s25 | 0.2101±0.0109 | 0.0217±0.0035 | 0.5827±0.0343 | 0.3841±0.0077 |
| log-spaced s25 | 0.2826±0.0115 | 0.0282±0.0013 | 0.6012±0.0532 | 0.4497±0.0105 |
| random-log s25 | 0.3154±0.0151 | 0.0291±0.0017 | 0.6070±0.0824 | 0.5372±0.0260 |
| ESN-384 | 0.3682±0.0219 | 0.0652±0.0053 | 1.0201±0.0172 | 0.9884±0.0081 |
| gamma s25 osc-only | 0.2837±0.0171 | 0.0754±0.0038 | 0.5461±0.0215 | 0.3860±0.0067 |
| gamma s25 field-only | 0.5441±0.0103 | 0.0309±0.0037 | 0.8119±0.0318 | 0.9672±0.0068 |
| gamma s25 no-quad | 0.2598±0.0104 | 0.0251±0.0042 | 0.7410±0.0338 | 0.3782±0.0069 |

Key paired results (gamma_s25 vs …):
- vs stride 1: NARMA −0.0162 (29/30, p=5.8e-8), Mackey −0.0016
  (29/30), Lorenz −0.0458 (26/30, p=5.9e-5), memory tie.
  **Odd stride 25 confirmed; now the default.**
- vs stride 24: NARMA −0.0132 (30/30), Mackey/Lorenz wins; memory
  stride 24 marginally better (+0.0009, 0/30). Pair-duplication
  explanation supported.
- vs log: NARMA −0.0706 (30/30), memory −0.0677 (30/30),
  Mackey −0.0068 (22/30, p=0.016), Lorenz −0.0292 ns (16/30).
- vs random-log: NARMA/memory 30/30, Mackey/Lorenz ns.
- vs ESN-384: all four tasks 30/30, large margins. Note log_s25
  also beats ESN 29–30/30 on all tasks: much of the ESN gap is the
  architecture (oscillators+field+quad), not gamma specifically.
- vs shuffled: parity everywhere (NARMA shuffled nominally ahead,
  11/30 wins for ordered, ns). **Order still does not matter;
  the gamma distribution does.**
- Ablations: full beats field-only 23–30/30 all tasks; beats
  osc-only on NARMA/Mackey/memory (27–30/30) but osc-only wins
  Lorenz (full wins 9/30). Quad features help except memory.
  Both parts contribute, task-dependently.

## Audio (synthetic formant digits, NOT real speech; 10 seeds)
Accuracy near chance for every variant/input: gamma log-mel 0.151,
complex-mel 0.187, phase-rotated complex-mel 0.194, raw waveform
0.096; log/ESN similar (0.09–0.22). Envelope-preserving phase
rotation changes nothing (0.187→0.194, ns): no phase-beyond-envelope
evidence. Waveform input is at chance. This synthetic task/split is
too hard for this readout/pooling; it does not overturn v2/v3 real
FSDD parity (~0.69–0.71), but audio remains **unproven**, and no
audio claim should be made from V4.

## Verdict against pre-registered criteria
- STRONG (new kind of AI): **NOT MET.** Gamma beats all baselines
  with p<0.05 on 2/4 tasks (NARMA, memory), not ≥3; ordered does
  not beat shuffled; audio fails.
- MODERATE (solid reservoir variant): **MET.** A genuinely strong,
  distinct reservoir architecture: gamma-distribution resonators +
  spectral fluid field + distant-pair coherence features beat
  log/random frequency banks and a 384-unit ESN on temporal
  regression/memory tasks, replicated across seed sets (v2/v3/v4)
  and implementations (Python/Rust).
- Honest one-liner: *a new reservoir architecture with a measured
  distribution effect — not a new kind of AI, not evidence about
  the Riemann Hypothesis, zeros-in-order not special.*
What would change the verdict: gamma winning on real audio/other
modalities vs matched baselines, ordered>shuffled, scaling laws,
or tasks where transformers/SSMs are the baseline and it still wins.
