# Riemann-CTT Reservoir (Rust)

Std-only Rust port of the Python reference in the parent repository.
Zero dependencies.

A bank of complex resonators whose frequencies follow the distribution
of Riemann zeta-zero heights (gamma_n) forces a dissipative spectral
vorticity field: Biot-Savart velocity recovery, advection + vortex
stretching, divergence-free projection, exact diffusion, 2/3
dealiasing, hard state bound. Only a linear ridge readout trains —
convex, fast, on-device, no cloud.

## Accuracy mode v0.7.0: single default, ensemble opt-in

`AccuracyModel` makes the accuracy/compute trade-off explicit.
`AccuracyMode::Single` is the default: one reservoir, fixed
`lambda = 1e-3` readout, 1x compute. `AccuracyMode::Ensemble`
must be selected explicitly: the v0.6.0 four reservoirs with
validation-tail lambda-selected readouts and mean prediction, at
roughly 4x reservoir/readout compute and memory.

```rust
use riemann_ctt_reservoir::{AccuracyMode, AccuracyModel, Config};

// Cheap default.
let mut model = AccuracyModel::fit_default(
    1, &Config::default(), &inputs, &targets, 200);

// Explicit accuracy mode, via config or AccuracyModel::fit(...,
// AccuracyMode::Ensemble).
let cfg = Config {
    accuracy_mode: AccuracyMode::Ensemble,
    ..Default::default()
};
let mut accurate = AccuracyModel::fit_configured(
    1, &cfg, &inputs, &targets, 200);
```

Honest trade-off: in the v0.6.0 fresh-seed comparison, ensemble
mean error versus single was 0.899x frozen Lorenz, 0.825x NARMA,
0.235x Mackey-Glass and 0.881x memory; with learned theta it was
0.726x Lorenz, 0.838x NARMA and 0.726x memory, with 0
catastrophes. That is roughly 10-27% smaller error on Lorenz,
NARMA and memory in those tests, and much larger on Mackey, for
4x compute. It is task-dependent, not guaranteed. Customers who
lose real money on a bad forecast can switch ensemble on;
everyone else keeps the cheaper single reservoir. Example:
`cargo run --release --example accuracy_mode`. 17 tests.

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
cargo run --release --example predictive_maintenance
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

## Measured results v0.6.0 (ensemble + lambda-selected readout, RESULTS_V14)
`ReservoirEnsemble`: 4 reservoirs sharing config/theta, each readout
lambda by validation tail, mean prediction. Fresh-seed confirmatory
vs single + fixed lambda=1e-3: frozen Lorenz 0.569 vs 0.632 (0.899x,
wins 19/20), NARMA 0.216 vs 0.262, Mackey 0.016 vs 0.067, memory
0.381 vs 0.432; evo theta Lorenz 0.310 vs 0.426 (0.726x), NARMA
0.149 vs 0.177, memory 0.057 vs 0.079; 0 catastrophes. Cost 4x
compute. Lambda selection alone is not recommended (Lorenz tail).

## Measured results v0.5.0 (perturbation learning, RESULTS_V7)
Phase dropped, theta=53 freq/global, direct full-reservoir 121 evals,
10 fresh seeds: (1+1)-ES 0.161/0.034/0.547/0.080, CMA-ES
0.168/0.036/0.375/0.079 (NARMA/Mackey/Lorenz/memory), frozen
0.248/0.064/0.621/0.435, LSTM 0.526/0.040/0.196/0.894,
GRU 0.472/0.039/0.260/0.740. Reservoir beats RNNs on NARMA+memory,
loses Lorenz. API: perturb_evo11 / perturb_cma / perturb_spsa /
perturb_nes.

## Measured results v0.2.0 (Rust, fresh seeds 81–110, RESULTS_V4)

Gamma coh_stride=25: NARMA-10 0.2120, Mackey-Glass 0.0214, Lorenz 0.5720, delay-15 memory 0.3820 — beats log-spaced (0.2826/0.0282/0.6012/0.4497), random-log and ESN-384 (0.3682/0.0652/1.0201/0.9884); shuffled gamma ties ordered, so the distribution helps, order does not. Audio synthetic test near chance; real FSDD parity from v2/v3. Full tables/stats: `../RESULTS_V4.md`.

## Earlier results (Python reference, fresh seeds 10–19, RESULTS_V2)

| Variant | NARMA-10 NRMSE ↓ | Mackey-Glass +10 ↓ | FSDD digits acc ↑ |
|---|---|---|---|
| gamma (zeta zeros) | 0.2376 | 0.0247 | 0.713 |
| log-spaced | 0.3043 | 0.0275 | 0.722 |
| random (log-uniform) | 0.3131 | 0.0279 | 0.720 |
| shuffled gamma | **0.2132** | **0.0191** | **0.730** |
| ESN baseline (384) | 0.3694 | 0.0817 | 0.724 |

Honest claim: the **gamma-distribution** resonator bank beats
log-spaced and log-random banks and a comparable ESN on
NARMA-10/Mackey-Glass (gamma beats log/random 10/10 paired seeds on
NARMA), and matches them on real speaker-independent spoken digits.
Shuffled gamma — same frequency set, permuted assignment — still
beats ordered gamma, so we do **not** claim the zeros in order are
special. This proves nothing about the Riemann Hypothesis; the zeros
are used as known constants.

## Run

```sh
cargo test
cargo run --release --example narma10
cargo run --release --example bench_v4 reg   # 30-seed confirmatory
cargo run --release --example bench_v4 audio
```

Note: the Rust RNG stream differs from numpy's, so random weights
differ per seed from Python; deterministic parts (gamma/log
frequencies, field maths) match, verified by golden tests.

## Licence

Riemann-CTT Reservoir Source-Available Licence 1.0 (see `LICENSE`):
individual non-commercial research allowed (research tier US$49.99,
https://payhip.com/b/6zHrs); commercial use, redistribution
(including Linux-distro packaging), and AI training/deployment
require a quote-first written commercial licence from Americo
Simoes (SimoesCTT) — see `../COMMERCIAL-LICENSING.md`, quote
requests to amexsimoes@gmail.com. No refunds.
