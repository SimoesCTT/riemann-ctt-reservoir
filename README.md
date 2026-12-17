# Riemann-CTT Reservoir

A reservoir computer whose resonators are tuned to mathematics instead of
randomness, coupled to a dissipative spectral fluid field.

**Status: v0.4.0 2026-12-18 (perturbation learning: (1+1)-evolutionary
hill climbing on frequency/phase/global offsets beats frozen reservoir
and same-budget random search, 20 fresh seeds; SPSA/NES weaker;
phase-only offsets do almost nothing; 10 tests). See RESULTS_V6.md.
Frozen reservoir remains the default configuration; perturbation is
the opt-in learning method. v0.3.0 added the phase-coefficient
front-end and an experimental trainable net that measured worse. Rust crate in `rust/` (std-only,
`cargo test`), Python reference in `src/`. Licence: `LICENSE`
(source-available, see below).**

## Architecture

```
input ──► oscillator bank (48 complex resonators, frequencies ∝ Riemann
          zeta-zero heights gamma_n, phase-native, fading memory)
      ──► forcing of a 3-component vorticity field on a 6^3 periodic grid
      ──► pseudo-spectral step: Biot-Savart velocity recovery,
          advection + vortex stretching, divergence-free projection,
          exact diffusion (alpha = 0.03), 2/3 dealiasing, hard state bound
      ──► features: input + oscillator real/imag + low-mode field spectra
      ──► ridge readout (the only trained part; convex, on-device)
```

Lineage: the resonator/phase encoding comes from Analog-CTT-Audio-Recorder
(24-point Riemann-zero projection of STFT phase); the spectral field comes
from CTT-Navier-Stokes-3D-Solver, with its dealias-mask bug fixed and the
standard vorticity terms (velocity recovery + stretching) restored.

## The honest question

Do zeta-zero frequencies actually help, or are they decoration? That is
decided by ablation, not assertion: `gamma` vs `log`-spaced vs `random` vs
`shuffled` (same gamma set, permuted assignment), plus a classic ESN
baseline, on NARMA-10, Mackey-Glass 10-step prediction, and synthetic
audio-digit classification. Measured results: `RESULTS.md` (v1) and `RESULTS_V2.md` (improved
config, fresh seeds, real FSDD audio; raw `benchmarks/results_v2.json`). Claims in any public post must match
that table.

## Run

```sh
python3 benchmarks/run_benchmarks.py   # numpy only
python3 -m pytest tests -q             # or run test functions directly
```

## Limits, plainly

- FSDD audio uses mel-magnitude frames, which discard waveform phase
  before the reservoir; waveform-level input is the next audio test.
- Shuffled gamma currently beats ordered gamma (see RESULTS_V2.md):
  the frequency distribution helps, exact assignment unproven.
- This is not a transformer replacement and proves nothing about the
  Riemann Hypothesis; the zeros are used as known constants.
- If gamma does not beat the ablations, the zeros get dropped and the
  reservoir stands on its own. That is the deal.

## Licence

Source-available licence in `LICENSE`: individual
non-commercial research allowed; commercial use, redistribution (including
Linux-distro packaging), and AI training/deployment require prior written
permission.
