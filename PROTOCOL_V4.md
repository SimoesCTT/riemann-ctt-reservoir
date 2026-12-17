# V4 confirmatory protocol — written before running, 2026-12-17
Question: is Riemann-CTT a genuinely new/better AI kind, or a reservoir
variant? Pre-registered criteria:
- STRONG (new-kind evidence): gamma_s25 beats log_s25, randomlog_s25 AND
  ESN-384 on >=3 of 4 regression tasks (paired sign test p<0.05, 30 fresh
  seeds 81-110) AND beats/matches on audio waveform+mel vs ESN/log, AND
  ablations show both oscillator bank and field contribute (full > osc-only
  and full > field-only paired), AND ordered gamma_s25 >= shuffled_s25
  (assignment/order matters, not just distribution).
- MODERATE (solid reservoir variant): beats baselines on >=2 tasks but
  order doesn't matter or audio is parity.
- WEAK/toy: fails baselines or ablations show one part carries all.
Tasks: NARMA-10, Mackey-Glass+10, Lorenz x->z+5, delay-15 memory recall.
Audio: synthetic formant digits 8kHz (NOT real speech; FSDD checkout gone,
real-audio claim stays at v2/v3 parity), inputs log-mel / complex-mel /
complex-mel phase-rotated (envelope-preserving) / raw waveform x16,
gamma_s25 vs log_s25 vs ESN, 10 seeds, speaker-scale held-out split.
Stats: mean, 95% CI, paired wins, exact two-sided sign test.
No tuning on seeds 81-110; stride 25 chosen from pair-counting argument.
Amendment before any V4 result was seen: audio reps reduced 25->8 per
class/speaker (480 utterances/job) for compute; classifier dual-form ridge
(same solution). Regression protocol unchanged.
