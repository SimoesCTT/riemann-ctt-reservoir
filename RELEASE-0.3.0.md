# Riemann-CTT Reservoir 0.3.0 — 2026-12-18
- Phase-coefficient front-end from Analog-CTT recorder PDF: gamma-scaled
  frequencies, Goertzel projection, soft gate, amp+phase features,
  overlap-add reconstruction (gamma beats log placement on chirp/formant
  reconstruction; 24-band corr 0.72-0.92, NOT lossless).
- TrainablePhaseNet: BPTT/Adam trainable coupling/radius/frequency/readout,
  gradient-checked, early-stopping variant. EXPERIMENTAL: measured worse
  than frozen reservoir (RESULTS_V5.md); frozen+ridge remains default.
- Scaling map: n_osc 24/48/96, grid 4 vs 6. Default 48/6 unchanged.
- 9/9 Rust tests, std-only. Protocol/results: PROTOCOL_V5.md, RESULTS_V5.md.
