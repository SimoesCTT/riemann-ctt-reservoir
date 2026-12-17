Riemann-CTT Reservoir 0.3.0 — next leap attempted, honest scorecard.

We built the phase-coefficient front-end from our Analog-CTT recorder paper (project audio onto Riemann-zero-scaled frequencies, store amplitude+phase, reconstruct), a fully trainable version (backprop through the oscillator bank — coupling, pole radius and frequencies all learn), and a scaling map. Pre-registered protocol, fresh seeds.

What worked: gamma frequency placement reconstructs chirp/formant signals better than log placement at 24 bands (corr 0.72/0.92 vs 0.64/0.87). Scaling 24→48 oscillators helps; 48→96 helps Mackey-Glass only.

What failed, plainly: training destroys the reservoir advantage — trainable loses to the frozen v0.2 reservoir 0/20 paired on NARMA/Mackey/Lorenz. Phase-coded audio classification stayed at chance for every input (our phase-advance features cancel the class signal — diagnosis in RESULTS_V5.md). And the recorder paper's >0.999 reconstruction claim does not reproduce at 24 bands: it's lossy, corr 0.72-0.92.

Frozen gamma reservoir + ridge remains the product. Next: cross-band relative-phase features, trainable forcing into the fluid field.

@ryanallis @masboyalexandria @ksanyok — you three engaged last time; feedback welcome, especially on the trainable failure.
https://github.com/SimoesCTT/riemann-ctt-reservoir
