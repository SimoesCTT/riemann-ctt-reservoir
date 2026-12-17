# V5 protocol — written before running, 2026-12-18

Question: next leap beyond v0.2.0 frozen reservoir. Three claims tested,
each with controls that can kill it. Fresh seeds 111+ (never used for
tuning; v4 used 81-110). No tuning on test seeds; hyper-parameters fixed
here from v4 config / standard values.

## A. Phase-coefficient front-end (Analog-CTT recorder PDF)
Implement PDF representation: project waveform onto frequencies scaled
from first N zeta zeros, f_n = f_min*(f_max/f_min)^(gamma_n/gamma_N),
STFT/Hann frames, store amplitude+phase, soft sigmoid noise gate.
Features per band: gated log-amplitude + [cos,sin] of phase-advance
deviation from expected advance (baseband derotation). Controls:
log-spaced frequencies (same count), shuffled gamma assignment,
amplitude-only (phase discarded), phase-only.
- A1 Reconstruction: overlap-add sinusoid synthesis from 24-band
  coefficients vs log-24 control, correlation on synthetic
  multi-tone/chirp/formant signals. PDF claims >0.999 / 100:1 —
  test it; report whatever number comes out.
- A2 Phase-coded classification: 10 classes with IDENTICAL harmonic
  magnitude spectra, differing only in harmonic phase offsets
  (f0/speaker-scale/noise varied, held-out scales). By construction
  amplitude-only must be ~chance; if phase-coeff also fails, phase
  front-end claim dies. Synthetic-by-construction, labelled as such;
  NOT a speech claim.
- A3 Formant-digit retry (v4 synthetic task, speaker-held-out) with
  phase-coeff input vs log-mel. Report even if near chance again.
- Temporal wedge (tau=11ns): compute survival weight at audio
  frequencies; if ~1 everywhere, say so (no-op), do not fake an effect.

## B. Trainable coupling (beyond frozen reservoir + ridge)
Backprop through the oscillator bank (BPTT, Adam, std-only Rust):
trainable complex input coupling w_i, per-oscillator pole radius AND
frequency offset, and readout over [Re z, Im z, |z|^2, coherence pairs].
Gradient-checked vs finite differences in tests.
- B1: trainable gamma-init vs frozen gamma+ridge (osc-only and full
  v0.2) vs trainable log-init vs trainable shuffled-init, on
  NARMA-10 / Mackey+10 / Lorenz / delay-15, 20 fresh seeds 111-130,
  same train/test lengths as v4. Paired sign tests.
- B2: do learned frequencies stay near gamma init or drift to a
  common solution regardless of init? Report mean |delta f| per init.
  If log-init catches up fully, gamma init is a convenience, not magic.
- Success = trainable beats frozen-full on >=2 tasks paired p<0.05.
  Failure reported as-is; frozen reservoir remains the product.

## C. Scaling
n_osc in {24,48,96} gamma full reservoir, NARMA+Mackey, 10 seeds
111-120, NRMSE vs feature dim. Grid 4 vs 6 at n_osc=48, NARMA.
Report diminishing returns honestly; no extrapolation beyond measured.

Verdict rules: each claim graded SUPPORTED / PARTIAL / FAILED against
above. No "new kind of AI" language regardless; v4 verdict stands
unless B1+A2 both strongly support and even then wording is
"trainable phase network", not new-kind.
