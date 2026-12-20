# Riemann-CTT Reservoir


<!-- payhip-funnel -->
> **▶ Get Riemann-CTT Reservoir ready to use:** [Buy on Payhip — instant download](https://payhip.com/b/6zHrs?utm_source=github&utm_medium=readme&utm_campaign=riemann-ctt-reservoir) · Support: amexsimoes@gmail.com
> Prefer building from source? This repo has you covered — see the install/build docs below.
<!-- /payhip-funnel -->

A reservoir computer whose resonators are tuned to mathematics instead of
randomness, coupled to a dissipative spectral fluid field.

**Status: v0.9.0 2026-12-21 (opt-in regime-conditioned residuals;
see below. v0.8.1 real-data bearing validation:
NASA IMS run-to-failure lead 26-123 h on failed bearings, but
a simple RMS threshold matches lead with fewer false episodes;
Ensemble buys seed/drift stability, Single is seed-sensitive.
CWRU load drift: Ensemble 0 false alerts, Single 6/12 runs.
Temperature drift untested. See RESULTS_REAL_DATA.md.
v0.8.0 synthetic edge demo; v0.7.0 AccuracyMode Single default,
Ensemble opt-in ~4x compute. 18 Rust tests, 11 Python tests.)**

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

## Regime-conditioned residuals v0.9.0 (opt-in)

Unconditioned one-step residuals detect dynamical change, not steady
offsets: a lean-mixture or low-voltage fault is *more* predictable
than healthy operation, so it scores below healthy. v0.9.0 adds an
opt-in `RegimeConditionedModel` (Rust and Python): one reservoir
per regime channel (e.g. RPM, load/TPS) driven only by that
channel, fixed-lambda ridge readouts predicting each monitored
channel from regime alone. Residual = actual - regime-expected, so
a steady offset the regime does not explain stays visible. Default
Single forecasting is unchanged.

Evidence (`SimoesCTT/riemann-car-diagnostics`, EngineFaultDB,
healthy-only training, same splits/thresholds): lean and
low-voltage detection 0.00 -> 0.28, rich mixture ties a plain RMS
baseline at 0.48, isolation 0.267 -> 0.387, false alarms 0.08 vs
RMS 0.00. On SCANIA Component X real fleet data no method
(Riemann, RMS, per-vehicle baselines, Wasserstein) separated fault
from healthy; Riemann's only edge was ~40% fewer false alarms than
RMS. Conditioning fixes steady-offset blindness where regime
channels are identified; it is not a proven diagnostic product.

## Edge predictive-maintenance demo v0.8.0 (synthetic)

What is this for, concretely? A forecasting/anomaly engine inside
products: predictive maintenance, battery health, HVAC energy,
water leak/flow anomaly, grid load, traffic flow, robot servo
faults, drone motor anomaly, wearable rhythm anomaly, retail
demand, fraud sequences — offline, on-device, cheap.

The demo makes one application tangible. A synthetic motor is
sampled once per minute (vibration mm/s, temperature C, current
A, daily load cycle). The reservoir trains on healthy data only
to predict vibration from temperature + current; the alert
threshold is calibrated on held-out healthy data (mean + 6 sigma,
12-minute persistence). A bearing fault then drifts in over
20 hours: vibration rises beyond what temperature/current
explain, the residual anomaly score crosses threshold, and the
alert fires before the synthetic failure point.

```sh
cd rust && cargo run --release --example predictive_maintenance
cargo run --release --example predictive_maintenance -- --seed 42 --csv scores.csv
```

Measured, seed 7: Single healthy RMSE 0.191 mm/s, threshold
0.727 mm/s, 0 false alerts, alert minute 4799, lead time
901 min (15.0 h) before synthetic failure at minute 5700.
Ensemble: RMSE 0.187, threshold 0.704, 0 false alerts, same
alert minute and lead time, at ~4x compute. Seeds 1/42/123/2026
agree: 0 false alerts, lead time 900-903 min both modes. In
this demo Single is enough; Ensemble earns its compute where a
missed fault or bad forecast costs real money.

Honest limit: synthetic deterministic data, NOT field
validation. No real motor, sensor or failure data; the lead
time is a property of the synthetic fault ramp, not a promise
for any real machine. Commercial deployment means fitting and
validating on your own telemetry — see `COMMERCIAL-LICENSING.md`.

## Real-data validation v0.8.1 (IMS + CWRU, honest scorecard)

Protocol written before results (`PROTOCOL_REAL_DATA.md`):
NASA IMS run-to-failure (3 tests, 12 bearings, all scored)
plus CWRU load/speed drift, Single vs Ensemble vs a log-RMS
level-threshold baseline, seeds 7/42/123, no cherry-picking.
Full tables in `RESULTS_REAL_DATA.md`; reproduce with
`benchmarks/extract_real_bearing_features.py` +
`cargo run --release --example real_data_benchmark`.

Headline: failed IMS bearings alert 26-123 h before end of
test in every mode, but non-failed bearings also alert
(peer-channel contamination — detection without isolation),
and the RMS baseline matches lead times with fewer false
episodes. Ensemble's measured value is stability: identical
59.3 h lead across seeds on IMS test3 where Single swings
25.8-63.8 h, and 0 false alerts under CWRU load drift where
Single false-alerts in 6/12 runs. Temperature drift is
untested (IMS/CWRU have no temperature channel; FEMTO
download unavailable). Lab data, not field validation.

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
