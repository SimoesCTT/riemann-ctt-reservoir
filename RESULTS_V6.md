# V6 results — perturbation learning (2026-12-18)

Protocol pre-registered in `PROTOCOL_V6.md` (incl. compute amendment
declared after seed-999 tuning, before test seeds). Americo's idea:
BPTT failed (v5), so learn by perturbation. Theta = 48 log-frequency
offsets + 48 phase offsets + 5 global log-scales around the frozen
reservoir (theta=0 is exactly v0.2); ridge readout refit per objective
evaluation; selection on validation segment, test segment untouched.
Raw: `benchmarks/results_v6_osc.txt`, `benchmarks/results_v6_full.txt`;
stats: `benchmarks/stats_v6.py`.

Caveat on absolute numbers: V6 splits/readout differ from v5 (ridge
train+val 2000, fixed lambda=1e-3, later test segment), so frozen
baselines here (e.g. Mackey frozen_full 0.062) are not comparable to
v5's 0.018. All V6 comparisons are within-protocol, same splits and
readout for every variant.

## Phase A — oscillator-bank perturbation, budget 301 evals, 20 seeds 131–150
Test NRMSE mean:
| | NARMA | Mackey | Lorenz | Memory |
|---|---|---|---|---|
| frozen_osc | 0.325 | 0.219 | 0.645 | 0.427 |
| frozen_full | 0.252 | 0.062 | 0.636 | 0.423 |
| train_gamma (BPTT) | 0.367 | 0.149 | 0.853 | 0.339 |
| SPSA | 0.301 | 0.195 | 0.626 | 0.142 |
| NES | 0.294 | 0.187 | 0.621 | 0.129 |
| **(1+1)-ES evo** | **0.242** | **0.119** | **0.455** | **0.086** |
| phase-only evo | 0.319 | 0.191 | 0.643 | 0.425 |
| global-only evo (12 seeds) | 0.316 | 0.165 | 0.500 | 0.384 |
| random search control | 0.272 | 0.158 | 0.549 | 0.110 |
| SPSA log-init (12 seeds) | 0.289 | 0.117 | 0.592 | 0.280 |

Paired sign tests (osc test):
- **(1+1)-ES beats frozen_osc 20/20 on all 4 tasks, beats the
  random-search control 20/20, 20/20, 20/20, 19/20, and beats
  BPTT-trainable 20/20, 19/20, 20/20, 20/20** (all p<=4e-5).
  Evolutionary perturbation is a working learning method here, and
  the gain is not mere selection: it beats same-budget random search.
- SPSA and NES also beat frozen_osc 20/20 everywhere, but lose to
  random search 0–1/20 everywhere: at 301 evals in 101 dims they are
  weaker optimisers than random sampling + selection. Their gains
  over frozen are real but mostly selection effect.
- Random search alone beats frozen_osc 20/20 on all tasks: the frozen
  reservoir has large headroom in its offsets/scales, and validation
  selection generalises (val vs test means within ~0.01–0.04; no
  serious validation overfitting for any method).
- **Phase-only perturbation does almost nothing** (0.319 vs 0.325
  NARMA; 0.425 vs 0.427 memory), as theory predicts: rotating input
  coupling phase mostly rotates oscillator state, which the ridge
  readout can undo. Phase offsets are not, by themselves, the key.
  The wins come from joint frequency/global (and phase) movement.
- Global-only evo is strong on Lorenz (0.500) but weak on
  NARMA/memory: per-oscillator frequency movement matters.
- SPSA from log-init vs gamma-init: mixed (log better Mackey/Lorenz
  osc, much worse memory; transfer worse). Gamma init is not magic
  under perturbation either; memory task is where gamma placement
  earns its keep.

## Transfer: theta learned on osc bank, applied to full reservoir
Test NRMSE mean (frozen_full in brackets):
| | NARMA (0.252) | Mackey (0.062) | Lorenz (0.636) | Memory (0.423) |
|---|---|---|---|---|
| SPSA | 0.224 | 0.058 | 0.620 | 0.124 |
| NES | 0.215 | 0.056 | 0.618 | 0.110 |
| **evo** | **0.182** | 0.071 | **0.452** | **0.068** |
| random | 0.204 | 0.064 | 0.531 | 0.093 |

Evo theta transfers: beats frozen_full paired 20/20 on NARMA, Lorenz
and memory (memory 0.423 -> 0.068, Lorenz 0.636 -> 0.452, NARMA
0.252 -> 0.182), but loses on Mackey (5/20; 0.071 vs 0.062) — the
fluid field already carries Mackey and osc-tuned offsets disturb it.
Pre-registered SUPPORTED criteria are met by Phase A alone
(beats frozen_osc >=3/4, beats random >=2/4, transfer beats
frozen_full >=2/4 — in fact 4/4, 4/4 and 3/4).

## Phase B — direct full-reservoir perturbation, budget 41 evals, 10 seeds 131–140
Test NRMSE mean (frozen_full same-seed subset in brackets):
| | NARMA (0.257) | Mackey (0.063) | Lorenz (0.631) | Memory (0.415) |
|---|---|---|---|---|
| SPSA | 0.238 | 0.050 | 0.623 | 0.302 |
| **evo** | **0.204** | **0.037** | **0.432** | **0.093** |
| random | 0.210 | 0.040 | 0.568 | 0.108 |

Direct full-reservoir evo beats frozen_full paired 10/10, 10/10, 9/10,
10/10 — including Mackey, which osc-transfer could not improve.
At only 41 evals evo does not significantly beat random search
(5/10, 6/10, 8/10, 7/10); its advantage over random emerged at the
301-eval Phase A budget. SPSA again beats frozen but loses to random.
Budget matters: perturbation learning here is compute-for-accuracy,
roughly 300 cheap osc evals (or ~40 expensive full evals) per task.

## Verdict
Perturbation learning works where BPTT did not — specifically
(1+1)-evolutionary hill climbing on frequency/phase/global offsets
with validation selection and ridge refit. It is still not a new
kind of AI (v4 verdict stands): it is derivative-free tuning of a
reservoir, and random search capturing much of the gain shows the
landscape is forgiving. But it is a genuine, replicated learning
method for this architecture: frozen is no longer the ceiling.
Next: larger Phase B budget, CMA-ES, per-task theta as a shipped
preset, and checking whether evo-tuned theta survives distribution
shift (train/val/test from different regimes).
