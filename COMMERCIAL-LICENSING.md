# Riemann-CTT Reservoir — Commercial Licensing

Riemann-CTT Reservoir is not priced as a download. The value is in
what a better forecast is worth inside a business: fewer bad calls,
cheaper compute than a large neural model, and a reservoir that
trains only a convex ridge readout — on-device, no cloud, std-only
Rust, zero dependencies.

Two tiers:

## 1. Research licence — US$49.99

- Individual, non-commercial research and education only, under the
  Riemann-CTT Reservoir Source-Available Licence 1.0 (`LICENSE`).
- Instant download via Payhip: https://payhip.com/b/6zHrs
- Includes the full source, benchmarks and results files.
- Does **not** cover business, product, service, internal-company,
  SaaS, embedded, consulting-deliverable, redistribution, or AI
  training/deployment use.

## 2. Commercial licence — quote-first

For companies and teams putting Riemann-CTT to work:

- Commercial use in a product, service, or internal forecasting /
  signal-processing pipeline, scoped in a written agreement
  (field of use, seats/deployments, term, territory).
- Integration help: fitting the reservoir to your series, choosing
  Single vs Ensemble accuracy mode for your compute budget, and
  honest benchmark design on your data before you commit.
- Support: direct email support from the author, agreed response
  terms in the licence.
- Redistribution / OEM / embedded rights and AI
  training/deployment rights are available only as expressly
  written into the agreement — never implied by buying the
  research download.
- Linux-distribution packaging remains unlicensed unless a
  separate written agreement says otherwise.

Pricing is quote-first because it depends on scope: a single
internal forecasting tool is not an OEM redistribution deal.
Tell us the use case and we will quote a flat licence fee —
no per-seat metering games, no cloud rent.

**Request a quote:** amexsimoes@gmail.com
Subject: `Riemann-CTT commercial licence`
Include: company, use case, deployment count, whether you need
redistribution or AI training/deployment rights, and support needs.

## Honest limits (read before you buy)

- Benchmark wins are task-dependent. Ensemble mode measured
  roughly 10–27% smaller mean error than single mode on
  Lorenz/NARMA/memory in fresh-seed tests (much larger on
  Mackey-Glass), at roughly 4x compute; single mode is the
  default. Lorenz still trails an LSTM baseline in descriptive
  comparison. See `RESULTS_V14.md` and `RELEASE-0.7.0.md`.
- The gamma frequency *distribution* helps; the zeta zeros in
  order are not claimed special, and nothing here proves
  anything about the Riemann Hypothesis.
- This is not a transformer replacement and not a guarantee of
  forecast profit. Evaluate on your own data first — the
  research licence exists for exactly that.
- No refunds. All sales final.

Copyright © 2026 Americo Simoes (SimoesCTT). All rights reserved.
