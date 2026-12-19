# Riemann-CTT Reservoir 0.8.0 — 2026-12-19

## Edge predictive-maintenance demo (synthetic)

v0.8.0 adds a concrete commercial application demo: a synthetic
motor monitored on-device by the reservoir.

- New public module `predictive_maintenance`:
  `generate_motor_series(seed, timeline)` (deterministic
  vibration mm/s, temperature C, current A at 1 sample/minute,
  daily load cycle, bearing-fault severity ramp),
  `run_predictive_maintenance_demo(seed, mode)` returning a
  `MaintenanceReport` (threshold, healthy RMSE, false alerts,
  alert minute, lead time, max score, full score series).
- Method: train on 3000 healthy minutes to predict vibration
  from temperature + current; calibrate the anomaly threshold on
  1000 held-out healthy minutes (residual mean + 6 sigma,
  12-minute persistence); monitor 2000 minutes through a fault
  drift that starts at minute 4500 and reaches synthetic failure
  at minute 5700.
- New CLI example:
  `cargo run --release --example predictive_maintenance`
  (`--seed N`, `--csv PATH` for anomaly scores). Prints Single
  and Ensemble side by side.

## Measured demo results

Seed 7: Single healthy RMSE 0.191 mm/s, threshold 0.727 mm/s,
0 false alerts, alert minute 4799, lead time 901 min (15.0 h),
max score 5.543 mm/s. Ensemble RMSE 0.187 mm/s, threshold
0.704 mm/s, 0 false alerts, alert minute 4799, lead time
901 min, max score 5.265 mm/s, at ~4x compute. Seeds
1/42/123/2026: 0 false alerts and 900-903 min lead time in both
modes. In this demo the cheap Single default is enough;
Ensemble is the opt-in for cases where a missed fault costs
more than the extra compute.

## Honest limits

Synthetic deterministic data only — NOT field validation. No
real motor, sensor, or failure data is involved, and the lead
time is a property of the synthetic 20-hour fault ramp, not a
promise for any real machine. Real deployment requires fitting
and validating on the customer's own telemetry, which is what
the commercial licence covers (see COMMERCIAL-LICENSING.md):
predictive maintenance, battery health, HVAC, water/grid/
traffic forecasting, robotics and drone anomaly detection,
demand and fraud sequences.

## Compatibility and tests

- Minor bump to 0.8.0: additive public module and example; no
  existing API changed.
- 17/17 Rust tests pass (3 new demo tests: determinism/fault
  ramp, Single alert-before-failure with no false alerts,
  Ensemble same), std-only, zero dependencies.
- Licence unchanged: research US$49.99 individual
  non-commercial; commercial use quote-first written licence.
  No refunds.
