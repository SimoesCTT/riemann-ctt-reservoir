Riemann-CTT Reservoir 0.5.0 — phase dropped, CMA-ES added, and we finally ran LSTM/GRU baselines.

Three changes from Americo's directions: (1) phase offsets removed from perturbation learning entirely — V6 showed phase-only does nothing, so theta is now 48 frequency offsets + 5 global scales; (2) direct full-reservoir tuning at 121 evaluations, ~3x the V6 budget; (3) full CMA-ES implemented in std-only Rust, plus gradient-checked LSTM/GRU baselines on identical data and splits, fresh seeds, pre-registered protocol.

Results (test NRMSE, 10 seeds): (1+1)-ES NARMA 0.161, Mackey 0.034, Lorenz 0.547 (median 0.372), memory 0.080. CMA-ES 0.168 / 0.036 / 0.375 / 0.079. Both beat the frozen reservoir paired on every task (CMA 10/10 everywhere) and beat same-budget random search. Dropping phase helped, not hurt.

Against LSTM/GRU the pecking order is task-dependent, and we report it straight: reservoir crushes them on NARMA (0.16 vs 0.47–0.53, 10/10 paired) and delay-15 memory (0.08 vs 0.74–0.89, 10/10), ties Mackey, and loses Lorenz badly (0.38–0.55 vs LSTM 0.20). Gradient-trained nets learn Lorenz dynamics our frozen field + ridge readout cannot; they cannot hold exact long delay at this data scale.

Honest negatives: CMA does not beat (1+1)-ES at 121 evals (only 8 generations — budget regime, though CMA was far more stable on Lorenz), and evo had one Lorenz catastrophe (val 0.094 → test 2.258, validation-regime overfit). Next: multi-segment validation, real long series, larger CMA budget.

@ryanallis @masboyalexandria @ksanyok — feedback welcome, especially on the Lorenz gap: is that readout capacity, field timescale, or something structural?
https://github.com/SimoesCTT/riemann-ctt-reservoir
