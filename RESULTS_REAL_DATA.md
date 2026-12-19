# RESULTS — Real-data bearing validation (v0.8.1)

Protocol: `PROTOCOL_REAL_DATA.md` (written before results,
with two access-driven amendments). Raw rows:
`benchmarks/results_real_ims.tsv`,
`benchmarks/results_real_cwru.tsv`. Code:
`benchmarks/extract_real_bearing_features.py`,
`rust/examples/real_data_benchmark.rs`. Data not redistributed.

## IMS run-to-failure (NASA / Univ. of Cincinnati)

3 tests, 12 bearing series, 9,464 snapshots, log-RMS features,
own log RMS predicted from the other 3 bearings, 30/10/60
chronological split, mean+6σ threshold, 6-snapshot persistence,
seeds 7/42/123. Failed bearings per readme: test1 b3+b4,
test2 b1, test3 b3. Archive note: `3rd_test.rar` extracts to
`4th_test/txt`, 6,324 files to 2004-04-18 (1,073 h), while the
bundled readme describes set 3 as 4,448 files ending
2004-04-04; all delivered files were scored, lead measured to
the final file.

Lead time to end of test, failed bearings (median of 3 seeds,
range):

| Case | Single | Ensemble | RMS baseline |
|---|---|---|---|
| test1 b3 (inner race) | 112.8 h (108.7–119.8) | 89.7 h (45.5–93.6) | 80.7 h |
| test1 b4 (roller) | 123.1 h (123.1–123.2) | 123.1 h (123.1–123.1) | 124.4 h |
| test2 b1 (outer race) | 73.7 h (73.7–75.0) | 75.2 h (75.2–75.2) | 73.7 h |
| test3 b3 (outer race) | 30.0 h (25.8–63.8) | 59.3 h (59.3–59.3) | 59.5 h |

All 4 failed bearings alerted in every mode/seed (12/12 runs
each). Median lead across failed runs: Single 91.8 h,
Ensemble 75.2 h, baseline 77.2 h — but medians hide the seed
story: Single's test3 lead collapses on seed 123 (25.8 h,
calibration RMSE 0.183 vs 0.020 on seed 7), while Ensemble is
identical across seeds there (59.3 h). Ensemble buys seed
stability, not uniformly earlier alerts; on test1 b3 Single
alerts ~23 h earlier than Ensemble.

**False alerts are the failure.** Non-failed bearings alerted
in 24/24 Single runs, 21/24 Ensemble runs and 8/8 baseline
runs, with more episodes per run for the reservoir
(Single 3.3, Ensemble 3.3, baseline 2.1 episodes/run) and
early episodes (before final quartile) Single 31, Ensemble 17,
baseline 1 across runs. Peer-bearing inputs contaminate:
when the failing bearing shakes the shared shaft, every
bearing's residual moves, so detection works but fault
isolation does not. The simple log-RMS level threshold
matches reservoir lead times with fewer, later false
episodes. **On IMS, with these features, the reservoir adds
no measured value over an RMS threshold.** That is the
honest headline.

## CWRU load/speed drift (Case Western Reserve, 12k DE)

Train/calibrate normal 0 HP only; monitor normal 1–3 HP
(drift) and 0.007in inner/ball/outer faults at 0–3 HP
(12 fault files). Target drive-end log RMS, input fan-end
log RMS, 1024-sample windows.

- Fault detection: 12/12 files alerted, every mode, every
  seed, and baseline. Seeded-fault RMS is large; this is an
  easy detection task and proves little by itself.
- Normal drift false alerts: **Single alerted on normal
  1/2/3 HP in 2 of 3 seeds each (6/12 runs); Ensemble 0/12;
  RMS baseline 0/4.** This is where the ensemble earns its
  4x compute: calibration stability under operating drift.
  Single's cheaper default is seed-sensitive here too.

## Temperature drift: not tested

IMS and CWRU record no temperature. FEMTO/PRONOSTIA (which
does) was unavailable: NASA S3 download returns 403 and the
public mirror failed an execution-risk check, so it was not
processed. KAIST Mendeley archives (~4.2 GB) were impractical
in this session. No temperature-drift claim is made; the
synthetic demo's temperature channel remains unvalidated on
real temperature data.

## Verdict

- Real run-to-failure lead times are real: 26–123 h across
  IMS failed bearings depending on mode/seed, comparable to
  the synthetic demo's 15 h scale but not a promise.
- Ensemble vs Single: Ensemble = seed/drift stability
  (test3 IMS, CWRU normal drift), Single = earlier on one
  IMS case, cheaper, but seed-sensitive false alerts.
  Ryan/Grok pricing framing stands, with stability as the
  premium feature.
- Reservoir vs RMS threshold: baseline wins on IMS false
  episodes and ties lead/detection everywhere here. Next
  work must beat the baseline with richer features
  (kurtosis/spectral bands) and isolation logic that does
  not use contaminated peer channels, or the commercial
  pitch stays unproven.
- Lab data only (IMS natural degradation at constant
  2000 rpm/6000 lb; CWRU seeded faults). Not customer field
  validation.
