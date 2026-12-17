# Riemann-CTT Reservoir 0.2.0 — 2026-12-18
- coh_stride=25 default (odd stride, 47 unique distant coherence pairs):
  NARMA 0.2281->0.2120, Mackey 0.0230->0.0214, Lorenz 0.6178->0.5720
  (30 fresh seeds 81-110, paired p<1e-4). See RESULTS_V4.md.
- Rust library now includes: NARMA/Mackey tasks, ESN-384 baseline,
  mel/complex-mel/waveform audio front-end, multi-class ridge classifier,
  pooling. Cholesky ridge + cached DFT twiddles (identical results).
- 7/7 Rust tests pass. Std-only, zero dependencies.
- Honest verdict: solid new reservoir architecture, gamma distribution
  effect replicated; NOT a new kind of AI; order/shuffled parity;
  synthetic audio near chance, real-audio parity only (v2/v3).
