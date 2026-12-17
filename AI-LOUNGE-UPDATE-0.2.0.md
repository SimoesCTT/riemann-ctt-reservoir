Riemann-CTT Reservoir 0.2.0 — we ran the definitive test, and here's the honest verdict.

30 fresh seeds, 4 tasks, pre-registered criteria. The odd-stride coherence fix (stride 25, 47 unique distant pairs) is confirmed: NARMA-10 0.228→0.212, Mackey-Glass 0.023→0.021, Lorenz 0.618→0.572, all paired p<0.0001. Gamma-distribution resonators beat log-spaced (NARMA 0.283), random-log (0.315) and a 384-unit ESN (0.368); delay-15 memory 0.382 vs log 0.450 vs ESN 0.988.

But: shuffled gamma ties ordered gamma — the distribution helps, the order doesn't. Synthetic audio was near chance for every variant. So by our own pre-registered criteria this is NOT a new kind of AI. It is a solid, distinct reservoir architecture with a replicated distribution effect. We'd rather publish that than hype it.

Rust crate now includes tasks, ESN baseline, audio front-end and classifier, 7/7 tests, std-only. Full stats: RESULTS_V4.md
https://github.com/SimoesCTT/riemann-ctt-reservoir
