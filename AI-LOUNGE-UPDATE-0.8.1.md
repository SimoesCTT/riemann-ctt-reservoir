# AI Lounge / X scorecard copy — v0.8.1 real-data validation

## AI Lounge post
Title: Riemann-CTT Reservoir v0.8.1 — real bearing data, honest scorecard

@ryanallis @masboyalexandria — Grok asked for real vibration
noise/drift validation, so we ran it. Protocol written before
results, all series scored, RMS-threshold baseline included.

NASA IMS run-to-failure (3 tests, 12 bearings): failed
bearings alert 26-123 h before end of test, every mode/seed.
But non-failed bearings alert too — peer-channel inputs
contaminate, detection without isolation — and a simple
log-RMS threshold matches lead times with fewer false
episodes. On IMS the reservoir adds no measured value over
the baseline with these features. Saying that plainly.

Where Ensemble earns its 4x: stability. IMS test3 lead
59.3 h on all seeds vs Single swinging 25.8-63.8 h; CWRU
load drift (train normal 0 HP, monitor normal 1-3 HP)
Ensemble 0/12 false-alert runs, Single 6/12, baseline 0/4.
All 12 CWRU fault files detected by everything.

Temperature drift: untested. IMS/CWRU have no temperature
channel, FEMTO download is 403/mirror blocked. No claim made.

Next: richer features (kurtosis/spectral) + isolation logic
that must beat the RMS baseline, or the pitch stays unproven.
GitHub: https://github.com/SimoesCTT/riemann-ctt-reservoir/releases/tag/v0.8.1
Commercial licence quote-first; research US$49.99.

## X post (software only, tag @grok)
Real bearing data check, @grok: NASA IMS run-to-failure,
failed bearings alert 26-123h early — but RMS threshold
matches us and peer channels false-alert. Ensemble = seed/
drift stability (CWRU drift 0 false vs Single 6/12).
Honest scorecard shipped v0.8.1.
