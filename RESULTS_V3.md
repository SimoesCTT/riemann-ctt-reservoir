# Measured results v3 — assignment control + phase-native audio, 2026-12-17

Raw data: `benchmarks/results_v3.json` (script `benchmarks/run_v3.py`).
Config as v2 (alpha=0.3, constant-Q damping Q=5, quadratic features,
audio input gain 4 for mel) unless stated. Tuning only on seeds 0–2.
Regression headline: 30 fresh seeds 20–49. Audio headline: 10 fresh
seeds 20–29, same speaker-independent FSDD protocol as v2 (2 of 6
speakers held out rotating, every 2nd utterance, 1000 train / 500
test, mean/std/last pooling, ridge readout). FSDD is the Free Spoken
Digit Dataset (real recorded speech, 6 speakers, 8 kHz; dataset not
vendored, local checkout only).

## Question 1: why did shuffled gamma beat ordered gamma?

In v1/v2 the golden-angle input phases, input-weight rows, forcing
columns and quadratic coherence-neighbour pairs are all fixed by
oscillator index, so "shuffled" is a random pairing of the gamma
frequency set to those fixed per-index quantities. V3 separates set /
order / assignment. NRMSE, lower better, mean ± 95% CI, 30 seeds:

| Variant | NARMA-10 | Mackey-Glass +10 |
|---|---|---|
| gamma ordered (v2) | 0.2362 ±0.0136 | 0.0191 ±0.0041 |
| gamma shuffled (seed+777 stream) | 0.2174 ±0.0142 | 0.0209 ±0.0034 |
| gamma permuted, 4 independent draws (mean of draws) | 0.2168 ±0.0131 | 0.0197 ±0.0027 |
| gamma ordered, random phases | 0.2376 ±0.0138 | 0.0195 ±0.0040 |
| log-spaced ordered | 0.3087 ±0.0131 | 0.0274 ±0.0011 |
| log-spaced permuted | 0.2912 ±0.0111 | 0.0273 ±0.0011 |
| random (log-uniform) | 0.3368 ±0.0155 | 0.0277 ±0.0011 |
| ESN baseline (384) | 0.3650 ±0.0163 | 0.0743 ±0.0057 |
| gamma ordered, no quadratic features | 0.2685 ±0.0135 | 0.0207 ±0.0043 |
| gamma permuted, no quadratic features | 0.2699 ±0.0125 | 0.0214 ±0.0033 |

Paired per seed (same data, same model draws; only the named factor
changes):

- Ordered vs permuted-mean gamma, NARMA: ordered worse by
  +0.0195 ±0.0034, permuted wins **30/30** seeds. Mackey: no
  difference (-0.0006 ±0.0042, 18/30).
- Ordered vs shuffled777, NARMA: +0.0188 ±0.0045, shuffled wins
  29/30. The v2 shuffled result was not assignment luck: four
  independent permutations all land at 0.2157–0.2183, and shuffled777
  is indistinguishable from their mean (+0.0007 ±0.0028, 15/15).
- Randomising only the input phases changes nothing
  (-0.0014 ±0.0033, 17/30): phase pairing is not the mechanism.
- Log-spaced shows the same permutation gain on NARMA
  (ordered worse by +0.0174 ±0.0055, permuted wins 28/29 non-tied):
  the effect is not gamma-specific.
- **Removing the quadratic features removes the gap entirely**
  (ordered 0.2685 vs permuted 0.2699, -0.0014 ±0.0050, 17/29).
  Quadratic features themselves are worth a lot (ordered with vs
  without: -0.0323 ±0.0025 NARMA, 30/30).

Mechanism: the quadratic coherence feature pairs oscillator *i* with
*i+1*. With ordered frequencies that pairs adjacent frequencies —
nearly redundant coherence features. Permuting the assignment pairs
distant frequencies, giving the readout diverse cross-frequency
coherence terms. The permutation "win" is a feature-pairing effect,
not evidence about frequency order per se.

Fix candidate: keep ordered frequencies but pair coherence terms at a
large stride (`coh_stride=24`, i.e. *i* with *i+24* mod 48, the
opposite half of the bank). Confirmatory test on fresh seeds below —
the stride was chosen from the mechanism (maximal index distance),
not swept on headline seeds.

Gamma vs baselines on these 30 seeds (ordered): beats log-spaced
30/30 NARMA (-0.0724 ±0.0048) and 26/30 Mackey (-0.0083 ±0.0039);
beats random 30/30 / 26/30; beats ESN 30/30 / 30/30. Permuted gamma
vs permuted log: 30/30 NARMA, 26/30 Mackey — the gamma *distribution*
advantage survives equalising the assignment treatment.

## Question 2: phase-native / waveform audio input

Input/gain selected only on tuning seeds 0–2 (gamma ordered).
Phase-native candidates (complex mel, baseband complex mel, ±log-mel,
global-norm variants, log-mel + phase-advance deviation) tuned at
0.20–0.58 accuracy; best was baseband complex mel + log-mel
(`cmel_bb_mag`, gain 4) at 0.583 tuning. Waveform candidates
(analytic waveform block-averaged ×16/×32) tuned at 0.31–0.33 —
near-unusable at this readout/pooling. Headline, fresh seeds 20–29,
accuracy, higher better:

| FSDD input / variant | Accuracy |
|---|---|
| mel magnitudes, gamma ordered (v2 input) | 0.6904 ±0.0466 |
| mel, gamma shuffled777 | 0.6916 ±0.0563 |
| mel, gamma permuted | 0.6984 ±0.0541 |
| mel, log-spaced | 0.6954 ±0.0609 |
| mel, ESN baseline | 0.6832 ±0.0712 |
| baseband complex mel + log-mel, gamma ordered | 0.5868 ±0.0507 |

Phase-native input is **worse** than mel magnitudes by
-0.1036 ±0.0228, losing 10/10 paired seeds. As implemented (absolute /
baseband-derotated complex bands fed as raw Re/Im sequences), keeping
phase hurts: speaker-dependent phase variation is noise to this
readout, and per-band normalisation destroys envelope cues (tuning
rows in the raw JSON). This does not show phase carries no
information; it shows this encoding does not extract it. The v2
phase-scramble collapse (0.71 → 0.15) also destroyed the temporal
envelope, so a phase-beyond-envelope claim is still unproven. A
cleaner test needs an envelope-preserving phase ablation (e.g.
random per-band constant phase rotation, or phase-advance features
with magnitude held fixed) — not yet run.

Note the mel headline here (0.690, seeds 20–29) vs v2 (0.713, seeds
10–19): different speaker splits, same protocol; all variants cluster
at 0.68–0.70 and paired differences between gamma/log/shuffled/ESN
are within noise (sign-test p ≥ 0.18). Real-audio parity, not a win.

Remaining audio rows from the v3 plan (phase-native permuted/log,
waveform headline) were not completed before the local FSDD checkout
was cleared; they are not needed to conclude phase-native-as-built
loses, but waveform headline numbers do not exist yet.

## Confirmatory: coh_stride=24 on fresh seeds

Run 2026-12-17 (daily private-improvement run). Fresh seeds 50–80,
30 seeds, paired. Seed 75 excluded before any reg2 result existed:
its NARMA-10 target series diverges to infinity (generator
instability); replaced by next fresh seed 80 for both tasks.
Baselines included on the same seeds. NRMSE, lower better:

| Variant | NARMA-10 | Mackey-Glass +10 |
|---|---|---|
| gamma ordered (stride 1) | 0.2281 ±0.0078 | 0.0221 ±0.0041 |
| **gamma ordered, coh_stride=24** | **0.2216 ±0.0078** | **0.0214 ±0.0039** |
| gamma permuted (perm9001) | 0.2073 ±0.0109 | 0.0216 ±0.0045 |
| gamma shuffled777 | 0.2080 ±0.0107 | 0.0214 ±0.0045 |
| log-spaced ordered | 0.2942 ±0.0106 | 0.0289 ±0.0016 |
| log-spaced, coh_stride=24 | 0.2853 ±0.0101 | 0.0273 ±0.0015 |
| random (log-uniform) | 0.3154 ±0.0154 | 0.0296 ±0.0016 |
| ESN baseline (384) | 0.3669 ±0.0164 | 0.0711 ±0.0042 |

Paired: coh24 beats ordered on NARMA (-0.0066 ±0.0025, 24/30,
sign p=0.0014) and Mackey (-0.0007 ±0.0003, 23 wins / 3 losses /
4 rounded ties). But it recovers only about a third of the
permutation gap: permuted still beats coh24 by 0.0142 ±0.0064 on
NARMA (28/30), shuffled by 0.0136 ±0.0060 (27/30); Mackey is a tie
against both. Coh24 gamma still beats log-coh24, log, random and
ESN on both tasks (NARMA 30/30 vs each; Mackey 21–30/30).

Why only partial: stride 24 on a 48-oscillator bank pairs *i* with
*i+24*, and the real coherence term is symmetric, so the 47 terms
contain only **24 unique pairs**, each duplicated. Permuted pairing
has 47 unique distant pairs. Next test (not yet run): an odd stride
near half the bank (e.g. 25), which keeps all 47 pairs unique and
distant, confirmed on another fresh seed set — stride chosen from
this counting argument, not swept on headline seeds. Until then,
permuted assignment remains the best NARMA configuration and
ordered+coh24 is a partial fix, not the answer. Default
`coh_stride` stays 1 in Python and Rust pending that test and
Americo's call; no release change made from this run.

## Honest reading

1. The shuffled-gamma mystery is solved: it is the quadratic
   coherence pairing, not the zeros and not phase assignment luck.
   Any frequency set gains ~0.017–0.020 NARMA from permuted pairing;
   removing quad features removes the gain.
2. Supported claim unchanged and strengthened: the gamma
   *distribution* bank beats log-spaced, random and ESN on
   NARMA-10 and Mackey-Glass (30 fresh seeds, paired wins above),
   and matches them on real spoken digits. "Zeros in order are
   special" remains unsupported — ordered assignment is, if
   anything, handicapped by adjacent coherence pairing until the
   stride fix is confirmed.
3. Phase-native audio as implemented is a regression (-10 points).
   Mel magnitudes stay the audio input. Phase-beyond-envelope is
   still an open question, not a selling point.
4. Coh_stride=24 confirms the pairing mechanism directionally
   (beats ordered, paired, both tasks, fresh seeds) but only
   recovers ~1/3 of the permutation gap, plausibly because stride
   24 duplicates coherence pairs (24 unique of 47). Odd-stride
   (25) confirmatory is the next increment.

## Release-gate assessment (2026-12-17 daily run)

- Gamma beats log + random + ESN on ≥2/3 tasks, fresh seeds ≥10,
  majority paired wins: **PASS on regression** (NARMA + Mackey,
  30 seeds, both seed sets 20–49 and 50–80; claim scoped to the
  gamma distribution). Audio is parity, not a win.
- Real audio ≥ ESN/log/random with waveform/phase input tested and
  phase ablation beyond envelope: **FAIL** — mel gamma 0.690 vs
  log 0.695 / ESN 0.683 (parity); phase-native input tested and
  worse (0.587); envelope-preserving phase ablation not yet run;
  waveform headline not completed.
- Ablations complete, attribution clear: **MOSTLY** — osc-only /
  field-only (v2), shuffled/permuted, random-phase, no-quad and
  coh24 (v3) done; phase-scramble-beyond-envelope and odd-stride
  coherence still open. Shuffled/permuted still wins on NARMA, so
  release wording must say "gamma distribution", not "zeros in
  order" — flagged for Americo.
- Reproducible: **PASS** — Python tests 10/10 this run, protocol
  and seeds documented here and in `results_v3.json`.
- Licence/pricing approval: **Americo's call** — draft licence
  remains draft in this tree; this run published nothing.

Gate not met overall (audio criterion fails). No Rust-port/release
recommendation from this run beyond what Americo has already
directed separately; the coh25 test and envelope-preserving phase
ablation are the next increments, in that order.
