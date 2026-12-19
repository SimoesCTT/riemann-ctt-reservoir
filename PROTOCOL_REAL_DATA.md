# PROTOCOL — Real-data bearing validation (written before results)

Date: 2026-12-19. Trigger: Grok/Americo — synthetic demo is not
enough; quantify lead time / false alerts under real vibration
noise and temperature drift, Single vs Ensemble.

## Datasets (public, legally downloadable, not redistributed here)

1. **NASA IMS Bearings** (Univ. of Cincinnati IMS, via NASA
   Prognostics Data Repository):
   https://phm-datasets.s3.amazonaws.com/NASA/4.+Bearings.zip
   Three run-to-failure tests, 4 bearings on one shaft, 20 kHz
   1-second vibration snapshots (test 1: 2 channels/bearing;
   tests 2–3: 1 channel/bearing). No temperature channel is
   recorded — temperature drift cannot be tested on IMS.
2. **FEMTO Bearing / PRONOSTIA** (FEMTO-ST, via NASA PCoE):
   https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip
   IEEE PHM 2012 challenge. Learning set = 6 accelerated
   run-to-failure bearings, 3 operating conditions
   (1800 rpm/4000 N, 1650/4200, 1500/5000), horizontal +
   vertical vibration 25.6 kHz (0.1 s every 10 s) and PT100
   temperature. The 11 truncated test bearings are excluded
   from the primary scorecard because their files contain no
   observed failure endpoint; only the 6 learning bearings
   (all of them) are scored.

Citation for both: NASA Prognostics Data Repository, NASA Ames
Research Center. Data files are NOT committed to this repo;
only extraction/benchmark code and derived summary statistics.

## Series scored (no cherry-picking)

- IMS: all 3 tests × all 4 bearings = 12 series. The bearing(s)
  named failed in the dataset readme are the positive cases;
  alerts on the other bearings count as false alerts (censored:
  test ended at the failed bearing, so a late alert on another
  bearing might be real degradation — reported, not hidden).
- FEMTO: all 6 learning bearings × horizontal channel (primary)
  and vertical channel (secondary, same protocol) = 12 series.

## Features (per snapshot)

- log RMS vibration of the target channel (IMS test 1: mean of
  the bearing's two channel RMS values, then log).
- IMS model input: log RMS of the other 3 bearings (common-mode
  load/speed drift is explained by peers; a failing bearing
  deviates). Target: own log RMS.
- FEMTO model input: temperature (z-scored on train split only).
  Target: log RMS vibration. This mirrors the synthetic demo
  (predict vibration from the channel a fault moves last).
- Snapshot timestamps from filenames; lead time in hours from
  alert timestamp to final snapshot timestamp.

## Fixed protocol (identical Single / Ensemble / baseline)

- Chronological split per series: first 30% train, next 10%
  calibration, remaining 60% monitor. No shuffling, no
  test-set peeking, no per-series tuning.
- Reservoir: shipped defaults (Config::default), AccuracyMode
  Single vs Ensemble, washout 50 snapshots, seeds 7 / 42 / 123
  (all reported; median + range). Ensemble = 4 members as
  shipped, ~4x compute.
- Anomaly score: |target − prediction| on monitor split.
  Threshold: calibration residual mean + 6σ (same rule as the
  synthetic demo). Alert: score above threshold for a
  persistent run — IMS 6 snapshots, FEMTO 36 snapshots
  (~6 min) — stamped at run start. Alert episodes counted
  with re-arm after score drops below threshold.
- Baseline (must beat or match to claim value): log-RMS level
  threshold, calibration mean + 6σ of log RMS itself, same
  persistence. No reservoir.
- Metrics per series/mode/seed: alert or not, lead hours,
  lead as % of monitored life, alert episodes, early episodes
  (starting before final quartile of the record), calibration
  residual RMSE. Failed-bearing lead and non-failed-bearing
  false alerts reported separately for IMS.
- Temperature drift (FEMTO): report temperature range and
  train→monitor mean shift per bearing, and whether alerts
  survive temperature as the only explanatory input. IMS:
  explicitly no temperature data.

## Claim rules

- Real lab run-to-failure data, not customer field data.
  Accelerated FEMTO lifetimes (hours) do not transfer as
  lead-time promises to real machines.
- If Single ≈ Ensemble, say keep Single (Ryan/Grok pricing
  point). If baseline RMS threshold matches the reservoir,
  say so — the reservoir then adds no measured value here.
- Failures (no alert, false alerts, early alerts) reported
  with the same prominence as successes. No seed, bearing,
  channel or test dropped after seeing results; any deviation
  from this protocol is documented as a deviation.

## Amendment 2026-12-19 (before any results, access-driven)

- NASA S3 links for both IMS and FEMTO return 403 today.
  IMS obtained instead from NASA Open Data legacy archive
  https://data.nasa.gov/docs/legacy/IMS.zip (same dataset,
  catalog.data.gov record, US government works licence).
- FEMTO official download unavailable (403) and the public
  GitHub mirror failed an execution-risk check, so it was not
  processed. Temperature-drift secondary therefore switches to
  KAIST rotating-machine dataset, Mendeley Data
  DOI 10.17632/ztmf3m7h5x.6, CC BY 4.0: vibration +
  temperature + motor current, normal / bearing inner / outer
  / misalignment / unbalance at 0/2/4 Nm load. This is NOT
  run-to-failure: it tests operating-condition drift only —
  train/calibrate on normal at one load, monitor normal at the
  other loads (false alerts under load+temperature shift) and
  fault conditions at all loads (detection). Features: 1-second
  windows, log RMS vibration (housing A x), inputs temperature
  A + current RMS z-scored on train. Same threshold/persistence
  rule (persistence 6 windows). All conditions reported.
- FEMTO lead-time claims are therefore NOT made; IMS is the
  run-to-failure lead-time evidence, KAIST is drift evidence.

## Amendment 2 (before results): drift secondary = CWRU

KAIST archives total ~4.2 GB, impractical here. Drift
secondary is Case Western Reserve University Bearing Data
Center, 12k drive-end, official files
https://engineering.case.edu/sites/default/files/<n>.mat :
normal 97-100 (0-3 HP), 0.007in inner-race 105-108, ball
118-121, outer-race@6 130-133 (each 0-3 HP). Windows 4096
samples, target log RMS drive-end, input log RMS fan-end
(peer channel). Train/calibrate on normal 0 HP only
(30%/10% chronological), monitor normal 1-3 HP (load/speed
drift false alerts) and all 12 fault files (detection),
persistence 6 windows, 10-window unscored washout per file,
same seeds/modes/baseline. Temperature drift remains
untested: IMS/CWRU record no temperature, FEMTO download
unavailable. No temperature claim will be made.
Correction (file lengths only, no results): CWRU windows are
1024 samples; train/calibrate split on normal 0 HP is
60%/20% (238 windows total; reservoir fit needs >washout+100),
washout 20. Monitor washout per file 10 windows.
