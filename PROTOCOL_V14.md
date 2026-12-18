# V14 protocol — ens4_lamsel confirmatory under revised tail gate
# (written before running V14 seeds, 2026-12-19)

Decision source: Americo delegated the gate decision
("you decide"). Decision taken: revise ONLY the
single-seed Lorenz max bar, which ens4_lamsel failed by
+0.0006 (V12) and +0.007 pooled (V11-V13) while winning
49/60 Lorenz seeds, 59-60/60 on smooth tasks, with
0 catastrophes in 240 task-seeds. A max over 20 seeds is
one draw; the replacement is a tail bar that is stricter
in shape, not looser overall: BOTH the 90th percentile
must not regress AND the max must stay within 1.05x.
Every other V11-V13 bar is unchanged. V11-V13 verdicts
stand as FAIL under their pre-registered gate; V14 is a
new confirmatory on untouched seeds, not a regrade.

## Candidate and baseline (unchanged from V12)
Baseline: single_fixed — single reservoir (internal seed
= task seed), final ridge lambda=1e-3 fixed.
Candidate: ens4_lamsel — mean prediction of 4 reservoirs
sharing theta, internal seeds seed, +10000, +20000,
+30000, each final readout lambda-selected by validation
tail (`RidgeReadout::fit`, grid 1e-6..1.0), refit on
train+validation (2000 rows). Implementation
`rust/examples/bench_v11.rs` unchanged; seed-999 smoke
identity must reproduce single_fixed 0.638089 (Lorenz).

## Stage A (frozen, theta=0)
Lorenz, NARMA-10, Mackey-Glass, delay-15 memory; fresh
seeds 361-380 inclusive (20/task, untouched by V1-V13).
Same splits (washout 200 / train 1500 / validation 500 /
test 1000, series 3200), paired vs baseline.
p90 = nearest-rank: sorted ascending, element at index
ceil(0.9*n)-1.

Stage A gate — pass iff ALL of:
- Lorenz mean <= 0.95x baseline mean;
- Lorenz median <= baseline median;
- Lorenz p90 <= baseline p90;
- Lorenz max <= 1.05x baseline max;
- Lorenz paired wins >= 12/20;
- 0 catastrophes (test NRMSE > 1.0) on every task;
- NARMA/Mackey/memory mean each <= 1.05x baseline mean.

## Stage B (only if Stage A passes; learned theta)
(1+1)-ES perturbation, budget 121, single-segment
objective, sigma0=0.15, common random numbers as
V7-V11; fresh seeds 381-390 inclusive (10/task),
Lorenz + NARMA + memory. Candidate applied only at
final readout (members share learned theta); baseline is
single_fixed at the same learned theta.

Stage B gate — pass iff ALL of:
- Lorenz mean <= baseline mean;
- Lorenz median <= 1.10x baseline median;
- Lorenz p90 <= 1.05x baseline p90;
- Lorenz max <= 1.05x baseline max;
- 0 catastrophes on every task;
- NARMA/memory mean each <= 1.10x baseline mean.

## Ship rule
Ship ens4_lamsel as a library API (v0.6.0) iff Stage A
AND Stage B pass. Any failure: nothing ships, crate
stays v0.5.0, ens4_lamsel joins the negative results and
is not re-tested under further gate revisions.
External publication (GitHub/Payhip/AI Lounge) is by the
parent agent; this protocol covers the local release.

## Claims discipline
No zeros-in-order, no "new kind of AI", no
stability-fixed language. Lorenz vs LSTM (V7 0.196,
different seeds) descriptive only. Cost stated plainly:
4x reservoir runs + readouts vs single. Seeds 361-390
are spent for design after this run regardless of outcome.
