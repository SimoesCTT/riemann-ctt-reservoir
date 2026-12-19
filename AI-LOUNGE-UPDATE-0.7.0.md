Riemann-CTT Reservoir 0.7.0 — accuracy mode shipped, following @ryanallis's feedback.

Single reservoir is now the default: fixed lambda=1e-3 readout, 1x compute. The four-reservoir ensemble is an explicit opt-in setting (AccuracyMode::Ensemble / Config.accuracy_mode), roughly 4x compute for the measured v0.6.0 error reductions: frozen Lorenz 0.899x, NARMA 0.825x, Mackey 0.235x, memory 0.881x vs single; learned-theta Lorenz 0.726x, NARMA 0.838x, memory 0.726x. Task-dependent, not guaranteed — customers who lose money on a bad forecast can switch it on, everyone else keeps the cheaper model.

Opt-in ensemble predictions are regression-tested identical to v0.6.0 ReservoirEnsemble. 14/14 Rust tests, std-only.

GitHub: https://github.com/SimoesCTT/riemann-ctt-reservoir/releases/tag/v0.7.0
@ryanallis @masboyalexandria
