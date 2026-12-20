# Changelog

Earlier releases are documented in `RELEASE-*.md`.

## v0.9.0 — 2026-12-21
- Opt-in `RegimeConditionedModel` (Rust + Python): exogenous
  regime reservoirs predict monitored channels; residual =
  actual - regime-expected. Fixes steady-offset blindness
  measured on EngineFaultDB (lean/low-voltage 0.00 -> 0.28,
  rich ties RMS 0.48, isolation 0.267 -> 0.387, false alarms
  0.08 vs RMS 0.00). SCANIA fleet data: no separation, ~40%
  fewer false alarms than RMS. Default Single unchanged.
