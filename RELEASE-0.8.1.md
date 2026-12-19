# Riemann-CTT Reservoir 0.8.1 — 2026-12-19

Real-data bearing validation release. No API change; adds
benchmark protocol, extraction script, benchmark runner and
results. Version bump 0.8.0 -> 0.8.1.

- PROTOCOL_REAL_DATA.md: written before results; NASA IMS
  run-to-failure (all 12 bearing series) + CWRU load drift,
  Single vs Ensemble vs log-RMS baseline, seeds 7/42/123.
  Amendments document NASA S3 403, FEMTO unavailability
  (temperature drift untested), KAIST size, CWRU design.
- RESULTS_REAL_DATA.md: IMS failed-bearing lead 26-123 h
  (mode/seed dependent), all alerted; non-failed bearings
  also alert (isolation failure, peer contamination);
  RMS baseline matches lead with fewer false episodes —
  reservoir adds no measured value over baseline on IMS
  with log-RMS features. Ensemble = seed/drift stability
  (IMS test3 59.3 h all seeds vs Single 25.8-63.8 h;
  CWRU normal drift Ensemble 0/12 false-alert runs vs
  Single 6/12; baseline 0/4, detects 12/12 faults).
- benchmarks/extract_real_bearing_features.py +
  rust/examples/real_data_benchmark.rs +
  benchmarks/results_real_ims.tsv / results_real_cwru.tsv.
  Dataset files not redistributed; download links and
  citations in protocol/script.
- Licence unchanged: research US$49.99 individual
  non-commercial; commercial quote-first. No refunds.
