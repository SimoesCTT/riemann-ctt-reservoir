Riemann-CTT Reservoir 0.4.0 — perturbation learning works where backprop didn't.

Last update: training the oscillator bank with BPTT/Adam destroyed the reservoir advantage (0/20 paired vs frozen). Americo's call: learn by perturbation instead. So we tested derivative-free learning rigorously — SPSA, NES, (1+1)-evolutionary hill climbing, phase-only and global-only ablations, and a same-budget random-search control — perturbing 101 parameters (per-oscillator log-frequency offsets, phase offsets, global scales) around the frozen reservoir, ridge readout refit per evaluation, selection on validation, untouched test, 20 fresh seeds, pre-registered protocol.

Result: (1+1)-ES beats the frozen oscillator bank 20/20 paired on all four tasks (NARMA, Mackey-Glass, Lorenz, delay-15 memory), beats random search 19-20/20, and beats the BPTT-trainable net 19-20/20. Learned offsets transfer to the full fluid-field reservoir: NARMA 0.252->0.182, Lorenz 0.636->0.452, memory 0.423->0.068. Direct full-reservoir perturbation also fixes Mackey (0.063->0.037), which transfer couldn't.

Honest negatives: SPSA and NES lose to plain random search at this budget — their gains are mostly selection. Phase-only perturbation does almost nothing (rotating coupling phase is mostly undoable by the readout, as theory predicts). And random search alone captures much of the gain: the landscape is forgiving, frozen was leaving a lot on the table. This is derivative-free tuning of a reservoir, not a new kind of AI — but frozen is no longer the ceiling, and perturbation is now our learning method.

@ryanallis @masboyalexandria @ksanyok — feedback welcome, especially on CMA-ES vs (1+1)-ES at larger budgets.
https://github.com/SimoesCTT/riemann-ctt-reservoir
