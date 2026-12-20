# Riemann-CTT Reservoir v0.9.0 — 2026-12-21

Opt-in regime-conditioned residuals (`RegimeConditionedModel`,
Rust + Python). One reservoir per regime channel, fixed-lambda
ridge readouts predict monitored channels from regime alone;
residual = actual - regime-expected. Default Single forecasting
unchanged; licence unchanged.

Evidence (SimoesCTT/riemann-car-diagnostics): EngineFaultDB
lean/low-voltage detection 0.00 -> 0.28, rich ties RMS 0.48,
isolation 0.267 -> 0.387, false alarms 0.08 vs RMS 0.00. SCANIA
Component X fleet: no separation for any method, ~40% fewer
false alarms than RMS. Not a diagnostic claim.

Tests: 18 Rust (15 integration + 3 unit), 11 Python, including
synthetic steady-offset tests in both languages.
