# Rust port results — 2026-12-17

Std-only crate in `rust/`, 6/6 tests pass (golden gamma/log frequencies
match Python, divergence-free field, echo-state, readout learning).

NARMA-10 example (`cargo run --release --example narma10`, seeds 10-14):

| Variant | Rust NRMSE | Python v2 (seeds 10-19) |
|---|---|---|
| gamma | 0.2282 | 0.2376 |
| log-spaced | 0.3031 | 0.3043 |
| random_log | 0.3212 | 0.3131 |
| shuffled gamma | 0.2126 | 0.2132 |

Rust reproduces the Python ordering and magnitudes (RNG stream differs
from numpy, so per-seed weights differ). Honest claim unchanged:
gamma-distribution bank beats log/random; shuffled still ahead, so
zeros-in-order is not claimed.
