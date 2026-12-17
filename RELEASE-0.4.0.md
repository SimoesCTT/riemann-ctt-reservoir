# Riemann-CTT Reservoir 0.4.0 — 2026-12-18
- Perturbation learning (Americo's suggestion after BPTT failed in v5):
  derivative-free optimisation of 101 parameters around the frozen
  reservoir (48 log-frequency offsets, 48 phase offsets, 5 global
  log-scales; theta=0 is exactly the frozen v0.2 reservoir), ridge
  readout refit per evaluation, validation selection, untouched test.
- New library API: Config freq_log_offsets/phase_offsets,
  RidgeReadout::fit_fixed, perturb_spsa / perturb_nes / perturb_evo11.
- Results (PROTOCOL_V6.md pre-registered, RESULTS_V6.md): (1+1)-ES
  beats frozen osc 20/20 paired on all 4 tasks, beats same-budget
  random search 19-20/20, beats BPTT-trainable 19-20/20; learned
  theta transfers to full reservoir (NARMA 0.252->0.182, Lorenz
  0.636->0.452, memory 0.423->0.068; Mackey transfer fails).
  Direct full-reservoir evo (41 evals, 10 seeds) beats frozen_full
  9-10/10 on all tasks incl. Mackey 0.063->0.037.
- Honest negatives: SPSA/NES lose to random search at this budget;
  phase-only perturbation does almost nothing; random search alone
  captures much of the gain (forgiving landscape). Not a new kind of
  AI; v4 verdict stands. Frozen remains default config.
- Speed: flat Gram/Cholesky ridge (366->128ms per fit, identical
  arithmetic), DFT twiddle cache no longer cloned per call.
- 10/10 Rust tests, std-only.
