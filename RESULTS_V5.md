# V5 results — phase front-end, trainable coupling, scaling (2026-12-18)

Protocol pre-registered in `PROTOCOL_V5.md`. Fresh seeds 111–130
(train), 111–120 (scale/audio). Raw: `benchmarks/results_v5_*.txt`.
Disclosure: first trainable run diverged (Adam step too large);
gradient clipping + per-group step scales added, stability tuned on
seed 999 only (outside test set), then one rerun. Early-stopping
variant also tried on seed 999: it always restored epoch 0.

## A. Phase-coefficient front-end (recorder PDF) — PARTIAL
Implemented: gamma-scaled frequencies f_n=f_min(f_max/f_min)^(γn/γN),
Goertzel projection, soft sigmoid gate, amplitude+phase features,
overlap-add reconstruction. α_RH=ln φ/2π (PDF prints a value off by
4e-8; corrected). Temporal wedge (τ=11ns) is a no-op at audio
frequencies (weight=1.0 at 30Hz–20kHz) — kept for fidelity, no effect.

A1 Reconstruction, 24 bands, correlation (SNR dB):
| signal | gamma | log | shuffled |
|---|---|---|---|
| multitone | 0.866 (4.0) | 0.870 (4.0) | 0.866 |
| chirp | **0.717 (1.7)** | 0.641 (1.2) | 0.717 |
| formant | **0.916 (5.7)** | 0.865 (5.3) | 0.916 |
Gamma placement beats log on chirp/formant, ties multitone.
Shuffled = gamma exactly (same set; reconstruction is order-invariant).
**PDF claim of >0.999 correlation / lossless 100:1 is NOT reproduced**
at 24 bands — representation is lossy, corr 0.72–0.92.

A2 Phase-coded classification (identical magnitude spectra, class =
harmonic phase offsets): **FAILED.** All inputs at chance (~0.10):
pc_full 0.102, pc_amp 0.104, pc_phase 0.092, pc_log 0.094,
pc_shuffled 0.107, log-mel 0.099. Diagnosis: phase-advance deviation
features cancel constant phase offsets by construction, and pooling
destroys absolute phase. Cross-band relative-phase features are the
untested fix. No audio claim.
A3 Formant-digit retry: pc_full 0.122 vs log-mel 0.141, both near
chance (v4 failure replicated). Audio remains unproven.

## B. Trainable coupling — FAILED (frozen reservoir wins)
BPTT/Adam through oscillator bank (trainable coupling, radius,
frequency, readout; gradient-checked vs finite differences).
NRMSE mean±95%CI, 20 seeds:
| | NARMA | Mackey | Lorenz | Memory |
|---|---|---|---|---|
| **frozen full (v0.2)** | **0.208** | **0.018** | 0.532 | 0.379 |
| frozen osc-only | 0.267 | 0.072 | **0.525** | 0.383 |
| train gamma-init | 0.345 | 2.133 | 0.998 | 0.405 |
| train log-init | 0.387 | 1.289 | 1.931 | 0.392 |
| train shuffled-init | 0.402 | 1.050 | 1.197 | **0.375** |
Trainable loses to frozen-full 0/20 paired on NARMA/Mackey/Lorenz
(memory 16/20 wins but worse mean — outliers). Mackey still diverges
on some seeds. Gamma-init beats log-init paired on Lorenz 19/20 and
memory 17/20, ties shuffled — init distribution matters even when
training, but training itself destroys the reservoir's advantage.
Learned frequencies barely drift (mean |Δf| 0.0001–0.0006).
Verdict: keep frozen reservoir + ridge as the product; trainable
code shipped as experimental, clearly labelled.

## C. Scaling — SUPPORTED with diminishing returns
Gamma full reservoir, 10 seeds, NRMSE:
| n_osc (dim) | NARMA | Mackey |
|---|---|---|
| 24 (432) | 0.234 | 0.026 |
| 48 (528) | **0.208** | 0.022 |
| 96 (720) | 0.212 | **0.018** |
24→48 helps both; 48→96 helps Mackey only, NARMA flat. Grid 4
(NARMA 0.225) worse than grid 6 (0.208). Default stays 48/6;
96 is a documented option for Mackey-like tasks.

## Overall
v0.3.0 = phase-coefficient front-end + reconstruction (gamma
placement measurably better than log for reconstruction), scaling
map, and a trainable variant that honestly failed to beat frozen.
The v0.2 frozen reservoir remains the superior AI here; v4 verdict
unchanged. Next real leap candidates: cross-band relative-phase
features, trainable forcing into the field (not just oscillators),
real-audio (FSDD) phase-coeff test.
