# Riemann-CTT Reservoir 0.7.0 — 2026-12-19

## Accuracy mode: single by default, ensemble opt-in

Ryan Allis's AI Lounge feedback was right: paying four times the
compute for smaller errors is a pricing call. v0.7.0 therefore
turns the v0.6.0 ensemble into an explicit customer setting
instead of the implied default.

- New `AccuracyMode` enum: `Single` (default) and `Ensemble`
  (explicit opt-in), with `member_count()`,
  `compute_multiplier()`, `is_ensemble()` and `as_str()`.
- New `Config.accuracy_mode`, defaulting to
  `AccuracyMode::Single`.
- New `AccuracyModel` with `fit(..., mode)`, `fit_default(...)`
  and `fit_configured(...)`, plus `mode()`, `member_count()`,
  `compute_multiplier()`, `lambdas()`, `reset()`, `step()` and
  `predict_series()`.
- Single mode is one reservoir with fixed `lambda = 1e-3`
  readout (`SINGLE_READOUT_LAMBDA`), matching the cheap baseline
  in the v0.6.0 confirmatory comparison. Lambda selection alone
  is deliberately not the default because it had Lorenz tail
  catastrophes in V11-V13.
- Ensemble mode is exactly the v0.6.0 `ReservoirEnsemble`: four
  reservoirs sharing config/learned theta, member seeds
  `cfg.seed + 10000*k`, validation-tail lambda-selected readouts,
  mean prediction. A regression test asserts opt-in ensemble
  predictions and lambdas are identical to `ReservoirEnsemble`.
- New runnable example:
  `cargo run --release --example accuracy_mode`.

## Honest compute trade-off

Ensemble costs roughly 4x reservoir/readout compute and memory.
Measured fresh-seed v0.6.0 mean-error ratios versus single were:
frozen Lorenz 0.899x, NARMA 0.825x, Mackey-Glass 0.235x, memory
0.881x; with learned theta, Lorenz 0.726x, NARMA 0.838x, memory
0.726x; 0 catastrophes. In plain terms, about 10-27% smaller
error on Lorenz/NARMA/memory in those tests, much larger on
Mackey, for 4x compute. Task-dependent, not guaranteed. Keep
Single unless a bad forecast costs more than the extra compute.

## Compatibility and tests

- Minor version bump to 0.7.0: new public API and a new
  `Config.accuracy_mode` field. Code using
  `Config { ..., ..Default::default() }` is unaffected;
  exhaustive `Config` literals must add the new field.
- Existing `Reservoir`, `RidgeReadout` and `ReservoirEnsemble`
  behaviour is unchanged.
- 14/14 Rust tests pass, std-only, zero dependencies.
- Licence unchanged: individual non-commercial research only;
  commercial use, redistribution and AI training/deployment
  require prior written permission.
