# Riemann-CTT Reservoir


<!-- payhip-funnel -->
> **▶ Get Riemann-CTT Reservoir ready to use:** [Buy on Payhip — instant download](https://payhip.com/b/6zHrs?utm_source=github&utm_medium=readme&utm_campaign=riemann-ctt-reservoir) · Support: amexsimoes@gmail.com
> Prefer building from source? This repo has you covered — see the install/build docs below.
<!-- /payhip-funnel -->

A reservoir computer whose resonators are tuned to mathematics instead of
randomness, coupled to a dissipative spectral fluid field.

**Status: v0.6.0 2026-12-19 (ReservoirEnsemble: 4 members sharing
theta, lambda-selected readouts, mean prediction. Fresh-seed
confirmatory vs single+fixed-lambda: frozen Lorenz 0.899x/NARMA
0.825x/Mackey 0.235x/memory 0.881x, evo Lorenz 0.726x/NARMA
0.838x/memory 0.726x, 0 catastrophes, 4x compute. See
RESULTS_V14.md. v0.5.0 perturbation learning below. 12 tests.)**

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
