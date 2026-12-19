# Riemann-CTT Reservoir


<!-- payhip-funnel -->
> **▶ Get Riemann-CTT Reservoir ready to use:** [Buy on Payhip — instant download](https://payhip.com/b/6zHrs?utm_source=github&utm_medium=readme&utm_campaign=riemann-ctt-reservoir) · Support: amexsimoes@gmail.com
> Prefer building from source? This repo has you covered — see the install/build docs below.
<!-- /payhip-funnel -->

A reservoir computer whose resonators are tuned to mathematics instead of
randomness, coupled to a dissipative spectral fluid field.

**Status: v0.7.0 2026-12-19 (AccuracyMode setting: Single is the
default cheap model; the v0.6.0 four-member ReservoirEnsemble is
explicit opt-in accuracy mode at roughly 4x compute. Fresh-seed
confirmatory vs single+fixed-lambda: frozen Lorenz 0.899x/NARMA
0.825x/Mackey 0.235x/memory 0.881x, evo Lorenz 0.726x/NARMA
0.838x/memory 0.726x, 0 catastrophes. See RESULTS_V14.md.
14 tests.)**

## Accuracy mode: single by default, ensemble opt-in

Paying four times the compute for smaller errors is a pricing
call, not something every user should be forced into. v0.7.0
therefore exposes the trade-off as a setting:

```rust
use riemann_ctt_reservoir::{AccuracyMode, AccuracyModel, Config};

// Default: one reservoir, fixed lambda=1e-3 readout, 1x compute.
let mut model = AccuracyModel::fit_default(
    1, &Config::default(), &inputs, &targets, 200);

// Opt-in accuracy mode: four reservoirs, lambda-selected readouts,
// mean prediction, roughly 4x compute/memory.
let cfg = Config {
    accuracy_mode: AccuracyMode::Ensemble,
    ..Default::default()
};
let mut accurate = AccuracyModel::fit_configured(
    1, &cfg, &inputs, &targets, 200);
```

Measured v0.6.0 mean-error reductions for ensemble versus the
single baseline were task-dependent: frozen Lorenz 10.1%, NARMA
17.5%, Mackey-Glass 76.5%, memory 11.9%; with learned theta,
Lorenz 27.4%, NARMA 16.2%, memory 27.4%. Those are benchmark
results, not a promise for every series. Keep `Single` unless a
bad forecast costs more than the extra compute. Run
`cargo run --release --example accuracy_mode` in `rust/`.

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

## Licence and pricing

Two tiers — see `COMMERCIAL-LICENSING.md`:

- **Research licence US$49.99** (Payhip, instant download):
  individual non-commercial research/education only.
- **Commercial licence, quote-first:** business/product/service
  use, integration help fitting the reservoir to your series,
  and author support, scoped in a written agreement. The value
  is the forecast, not the download — email
  **amexsimoes@gmail.com** (subject: `Riemann-CTT commercial
  licence`) with company, use case and deployment count for a
  flat-fee quote.

Source-available licence in `LICENSE`: individual
non-commercial research allowed; commercial use, redistribution (including
Linux-distro packaging), and AI training/deployment require prior written
permission. No refunds.
