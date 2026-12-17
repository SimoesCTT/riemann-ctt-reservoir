# V7 results — larger direct Phase B, CMA-ES, LSTM/GRU (2026-12-18)

Protocol pre-registered in `PROTOCOL_V7.md` (incl. seed-999 tuning
amendments declared before test seeds). Americo's directions: phase
offsets dropped entirely, theta = 48 log-frequency offsets + 5 global
log-scales (53 dims); direct full-reservoir perturbation at budget
**121 evals** (~3x V6 Phase B); CMA-ES added; LSTM/GRU baselines on
identical series/splits. Fresh seeds 151–160, 10 per task. Raw:
`benchmarks/results_v7_full.txt`, `benchmarks/results_v7_rnn.txt`;
stats: `benchmarks/stats_v7.py`.

## Test NRMSE mean / median (validation mean in brackets)
| | NARMA | Mackey | Lorenz | Memory |
|---|---|---|---|---|
| frozen_full | 0.248/0.249 (0.257) | 0.064/0.066 (0.062) | 0.621/0.614 (0.591) | 0.435/0.433 (0.519) |
| **(1+1)-ES evo** | **0.161/0.159 (0.151)** | **0.034/0.035 (0.033)** | 0.547/0.372 (0.275) | 0.080/0.074 (0.088) |
| CMA-ES | 0.168/0.165 (0.162) | 0.036/0.036 (0.035) | **0.375/0.335 (0.335)** | **0.079/0.077 (0.090)** |
| random control | 0.182/0.180 (0.180) | 0.038/0.037 (0.037) | 0.496/0.518 (0.450) | 0.108/0.104 (0.133) |
| LSTM h64 (16,961 params) | 0.526/0.530 (0.561) | 0.040/0.041 (0.058) | **0.196/0.136 (0.273)** | 0.894/0.902 (0.939) |
| GRU h32 (3,361 params) | 0.472/0.467 (0.490) | 0.039/0.036 (0.044) | 0.260/0.274 (0.245) | 0.740/0.720 (0.806) |

## Paired sign tests (wins/10, exact two-sided p)
- evo vs frozen: 10/10, 10/10, 9/10, 10/10 (p≤0.021 all tasks).
- CMA vs frozen: **10/10 on all four tasks** (p=0.002 each).
- evo vs random: 9/10 (p=0.021), 8/10, 8/10, 9/10 (p=0.021).
- CMA vs random: 9/10 (p=0.021), 7/10, **10/10 (p=0.002)**, 9/10 (p=0.021).
- CMA vs evo: 5/10, 2/10, 6/10, 4/10 — no significant difference
  anywhere. CMA is not the better optimiser at this budget; evo is
  better on NARMA/Mackey means, CMA far more stable on Lorenz.
- Reservoir (evo or CMA) vs LSTM and GRU: **10/10 on NARMA and
  memory** (p=0.002), tied on Mackey (5–6/10), **loses Lorenz**
  (0/10 vs LSTM, 1–2/10 vs GRU).

## Verdicts against pre-registered criteria
- **Freq/global-only learning: SUPPORTED.** Dropping phase did not
  hurt — it helped. Both optimisers beat frozen on all tasks and
  random search on ≥2/4 at p<0.05 (CMA 3/4). Against V6 direct-full
  (41 evals, different seeds, descriptive only): NARMA 0.204→0.161,
  Mackey 0.037→0.034, Lorenz 0.432→0.375 (CMA), memory 0.093→0.079.
  Bigger budget + fewer, useful coordinates works.
- **CMA-ES: PARTIAL.** Beats random on 3/4, does not beat (1+1)-ES.
  Only 8 generations at 121 evals in 53 dims — a budget-regime
  result, not a general CMA verdict. Its Lorenz stability is the
  standout: mean 0.375, no catastrophic seed.
- **Reservoir vs LSTM/GRU: no overall superiority — task-dependent
  pecking order.** Reservoir crushes RNNs on NARMA (0.16 vs 0.47–0.53)
  and delay-15 memory (0.08 vs 0.74–0.89), ties Mackey (~0.035–0.04),
  and loses Lorenz badly (0.38–0.55 vs LSTM 0.20). Gradient-trained
  recurrent nets learn Lorenz dynamics our frozen field + ridge
  readout cannot; they cannot hold a 15-step exact delay or NARMA's
  nonlinear memory at this data scale. Compute was not matched
  (RNN: ~58/43 epochs early-stopped + retrain; reservoir: 121
  objective evals), so this is a capability map, not an efficiency
  claim.

## Honest negatives / diagnostics
- **Evo Lorenz catastrophe:** seed 152 val 0.094 → test 2.258.
  Hill-climbing found a theta that fits the validation regime and
  explodes on the test regime; mean 0.547 vs median 0.372. CMA's
  population search did not do this on any seed. Validation
  selection at larger budgets can overfit chaotic tasks — next step
  is multi-segment validation or a stability penalty, not more evals.
- Random search still captures much of the gain (NARMA 0.182 vs
  evo 0.161): landscape remains forgiving.
- RNN memory failure is partly protocol: truncated BPTT chunk 64
  with online updates is a hard way to learn exact delay-15; a
  tuned PyTorch LSTM might do better. Our numpy baselines are
  gradient-checked and seed-999 tuned, but they are not the last
  word on LSTM/GRU.
- Still not a new kind of AI (v4 verdict stands). Real-task evidence
  remains FSDD real speech parity (v2/v3); V7 tasks are synthetic
  dynamical systems. Next: real long series (electricity/temperature),
  multi-segment validation for Lorenz stability, per-task theta
  presets shipped, CMA at larger budget with sep-CMA variant.

## Speed
Spectral-field derivative fields via exact real differentiation
matrices instead of 18 inverse DFTs/step; golden feature checksums
identical to pre-change implementation. Full objective
896ms → 499ms on this VM. 11/11 Rust tests.
