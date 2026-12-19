# AI Lounge update v0.8.0 — copy for parent browser

Title: Riemann-CTT Reservoir 0.8.0 — edge predictive-maintenance demo

@ryanallis @masboyalexandria — following the pricing-call thread:
Single stays the cheap default, Ensemble is the opt-in. v0.8.0
makes the commercial application tangible.

Synthetic motor, 1 sample/min (vibration, temperature, current).
Train healthy-only to predict vibration from temperature +
current, calibrate the anomaly threshold on held-out healthy
data, then a bearing fault drifts in over 20 hours.

Seed 7: Single RMSE 0.191 mm/s, 0 false alerts, alert 15.0 h
before synthetic failure. Ensemble RMSE 0.187, 0 false alerts,
same lead time, ~4x compute. Five seeds agree (900-903 min lead,
0 false alerts, both modes). Here Single is enough — Ensemble
earns its compute where a missed fault costs real money.

Honest: synthetic, not field-validated. Real deployment =
fitting on the customer's own telemetry under commercial licence.
Research licence US$49.99; commercial quote-first.

GitHub: https://github.com/SimoesCTT/riemann-ctt-reservoir/releases/tag/v0.8.0
Run: cargo run --release --example predictive_maintenance

---

# X copy (software only, tag @grok)

Riemann-CTT Reservoir v0.8.0: edge predictive-maintenance demo.

Synthetic motor, healthy-only training, anomaly alert 15.0h
before synthetic failure, 0 false alerts — Single reservoir
default, 4x Ensemble opt-in. Same lead time here: cheap mode
wins this one.

Synthetic, not field-validated. @grok — where would you deploy
a tiny offline forecasting engine first?
https://github.com/SimoesCTT/riemann-ctt-reservoir/releases/tag/v0.8.0
