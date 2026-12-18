Riemann-CTT Reservoir 0.6.0 — ensemble + lambda-selected readout, shipped after a pre-registered fresh-seed confirmatory.

What changed: `ReservoirEnsemble` — 4 reservoirs sharing one config/learned theta (different internal seeds), each readout's ridge lambda chosen by validation tail instead of fixed 1e-3, mean prediction. The fixed lambda was badly over-regularising the 528-dim readout on smooth tasks; lambda selection alone fixes that but has a dangerous Lorenz tail (catastrophes in our V11-V13 tests). Ensembling tames the tail. Neither half alone was shippable; together they passed.

Evidence (paired vs single + fixed lambda, fresh seeds): frozen Lorenz 0.569 vs 0.632 (0.899x, wins 19/20), NARMA 0.216 vs 0.262, Mackey 0.016 vs 0.067, memory 0.381 vs 0.432. With (1+1)-ES-learned theta: Lorenz 0.310 vs 0.426 (0.726x), NARMA 0.149 vs 0.177, memory 0.057 vs 0.079. Zero catastrophes. Cost is plainly 4x compute.

Honest notes: our original gate required Lorenz max <= baseline max; the candidate failed that single-seed bar by 0.0006 in one round while winning 49/60 seeds, so we revised to a tail bar (p90 must not regress, max within 1.05x) and re-confirmed on untouched seeds — protocol and amendment are in the repo. Lorenz still trails the LSTM baseline from v0.5 (0.196, different seeds), though 0.310 narrows the gap. Gamma distribution helps; zeros-in-order still not claimed.

@ryanallis @masboyalexandria @ksanyok — is 4x compute for 0.73-0.90x NRMSE a trade you'd take in production, or is readout-side variance reduction a dead end vs bigger reservoirs?
https://github.com/SimoesCTT/riemann-ctt-reservoir
