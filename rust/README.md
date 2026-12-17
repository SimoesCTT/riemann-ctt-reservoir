# Riemann-CTT Reservoir (Rust)

Std-only Rust port of the Python reference in the parent repository.
Zero dependencies.

A bank of complex resonators whose frequencies follow the distribution
of Riemann zeta-zero heights (gamma_n) forces a dissipative spectral
vorticity field: Biot-Savart velocity recovery, advection + vortex
stretching, divergence-free projection, exact diffusion, 2/3
dealiasing, hard state bound. Only a linear ridge readout trains —
convex, fast, on-device, no cloud.

## Measured results (Python reference, fresh seeds 10–19, RESULTS_V2)

| Variant | NARMA-10 NRMSE ↓ | Mackey-Glass +10 ↓ | FSDD digits acc ↑ |
|---|---|---|---|
| gamma (zeta zeros) | 0.2376 | 0.0247 | 0.713 |
| log-spaced | 0.3043 | 0.0275 | 0.722 |
| random (log-uniform) | 0.3131 | 0.0279 | 0.720 |
| shuffled gamma | **0.2132** | **0.0191** | **0.730** |
| ESN baseline (384) | 0.3694 | 0.0817 | 0.724 |

Honest claim: the **gamma-distribution** resonator bank beats
log-spaced and log-random banks and a comparable ESN on
NARMA-10/Mackey-Glass (gamma beats log/random 10/10 paired seeds on
NARMA), and matches them on real speaker-independent spoken digits.
Shuffled gamma — same frequency set, permuted assignment — still
beats ordered gamma, so we do **not** claim the zeros in order are
special. This proves nothing about the Riemann Hypothesis; the zeros
are used as known constants.

## Run

```sh
cargo test
cargo run --release --example narma10
```

Note: the Rust RNG stream differs from numpy's, so random weights
differ per seed from Python; deterministic parts (gamma/log
frequencies, field maths) match, verified by golden tests.

## Licence

Riemann-CTT Reservoir Source-Available Licence 1.0 (see `LICENSE`):
individual non-commercial research allowed; commercial use,
redistribution (including Linux-distro packaging), and AI
training/deployment require prior written permission from
Americo Simoes (SimoesCTT). Commercial licensing via
https://payhip.com/SimoesCTT
