# Riemann-CTT Reservoir 0.5.0 — 2026-12-18
- Phase offsets dropped from perturbation learning (Americo's call;
  V6 phase-only null). Theta is now 53 dims: 48 log-frequency
  offsets + 5 global log-scales. `Config.phase_offsets` kept for API
  compatibility, deprecated for learning.
- New library API: `perturb_cma` — full CMA-ES (Hansen equations,
  rank-one + rank-mu covariance, CSA step size, Jacobi
  eigendecomposition), std-only.
- Larger direct full-reservoir Phase B: 121 objective evals
  (~3x V6), fresh seeds 151–160, pre-registered PROTOCOL_V7.md.
  Results (RESULTS_V7.md): (1+1)-ES NARMA 0.161, Mackey 0.034,
  Lorenz 0.547/med 0.372, memory 0.080; CMA-ES 0.168 / 0.036 /
  0.375 / 0.079; both beat frozen_full paired on all tasks
  (CMA 10/10 everywhere) and same-budget random search on ≥2/4
  tasks at p<0.05 (CMA 3/4). CMA does not beat (1+1)-ES at this
  budget (8 generations) but is far more stable on Lorenz.
- LSTM/GRU baselines (numpy, gradient-checked, seed-999 tuned,
  identical series/splits): reservoir beats both 10/10 paired on
  NARMA (0.16 vs 0.47–0.53) and delay-15 memory (0.08 vs
  0.74–0.89), ties Mackey, loses Lorenz (0.38–0.55 vs LSTM 0.20).
  Task-dependent pecking order; no overall superiority claimed.
- Honest negative: evo Lorenz seed 152 val 0.094 → test 2.258
  (validation-regime overfit). Multi-segment validation is next.
- Speed: exact real spectral differentiation matrices replace 18
  inverse DFTs/step (golden checksums identical); full objective
  896ms → 499ms. Row-major ridge mean/scale.
- 11/11 Rust tests, std-only. Frozen remains default config;
  perturbation (evo or CMA) is the opt-in learning method.
