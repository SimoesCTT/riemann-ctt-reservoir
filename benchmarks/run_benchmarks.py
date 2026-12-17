"""Benchmarks + ablations for the Riemann-CTT reservoir.

Tasks: NARMA-10, Mackey-Glass (10-step-ahead), synthetic audio-digit
classification (formant-like synthetic waveforms, NOT a real speech corpus).
Variants: gamma / log / random / shuffled resonator frequencies + ESN.
All models share the same ridge readout protocol (lambda on validation tail).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ctt_reservoir import CTTReservoir, ESNBaseline, RidgeReadout  # noqa: E402

VARIANTS = ["gamma", "log", "random", "shuffled", "esn"]


def make_model(variant, input_dim, seed):
    if variant == "esn":
        return ESNBaseline(input_dim, n_units=384, leak=1.0, seed=seed)
    return CTTReservoir(input_dim, freq_kind=variant, seed=seed)


def narma10(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, n + 20)
    y = np.zeros(n + 20)
    for t in range(10, n + 19):
        y[t + 1] = (0.3 * y[t] + 0.05 * y[t] * np.sum(y[t - 9:t + 1])
                    + 1.5 * u[t - 9] * u[t] + 0.1)
    return u[20:, None], y[20:]


def mackey_glass(n, seed, tau=17, horizon=10):
    rng = np.random.default_rng(seed)
    dt, total = 0.1, (n + horizon) * 10 + 2000
    x = np.empty(total)
    x[:2000] = 1.2 + 0.01 * rng.standard_normal(2000)
    delay = int(tau / dt)
    for t in range(1999, total - 1):
        xd = x[t - delay]
        dx = 0.2 * xd / (1 + xd ** 10) - 0.1 * x[t]
        x[t + 1] = x[t] + dt * dx
    series = x[2000::10]
    inputs = series[:n, None]
    targets = series[horizon:horizon + n]
    return inputs, targets


def synth_digit(c, rng, length=60):
    """Synthetic formant-like 'digit': 3 segments, class-specific pattern."""
    t = np.arange(length)
    f0 = 0.030 + 0.006 * c + rng.normal(0, 0.0015)
    mult = [1.0, 1.0 + 0.12 * ((c * 7) % 5 - 2), 1.0 + 0.10 * ((c * 3) % 5 - 2)]
    freq = np.empty(length)
    for s in range(3):
        freq[s * 20:(s + 1) * 20] = f0 * mult[s]
    phase = 2 * np.pi * np.cumsum(freq) + rng.uniform(0, 2 * np.pi)
    env = np.sin(np.pi * t / length) ** 0.5
    sig = env * (np.sin(phase) + 0.6 * np.sin(2 * phase + 0.7)
                 + 0.35 * np.sin(3.7 * phase + 1.9)
                 + 0.25 * np.sin((5 + c) * phase))
    sig += rng.normal(0, 0.08, length)
    return sig[:, None]


def eval_regression(variant, gen, seed, n_train=2500, n_test=1000, washout=200):
    u, y = gen(n_train + n_test + washout, seed)
    model = make_model(variant, 1, seed)
    feats = model.run(u, washout=washout)
    y = y[washout:]
    readout = RidgeReadout().fit(feats[:n_train], y[:n_train])
    pred = readout.predict(feats[n_train:n_train + n_test]).ravel()
    true = y[n_train:n_train + n_test]
    nrmse = float(np.sqrt(np.mean((pred - true) ** 2)) / np.std(true))
    return nrmse


def eval_digits(variant, seed, n_train=300, n_test=150):
    rng = np.random.default_rng(seed + 999)
    def dataset(n):
        X, labels = [], []
        for i in range(n):
            c = i % 10
            sig = synth_digit(c, rng)
            model = make_model(variant, 1, seed)
            feats = model.run(sig, washout=5)
            X.append(np.concatenate([feats.mean(0), feats.std(0), feats[-1]]))
            labels.append(c)
        return np.array(X), np.array(labels)
    Xtr, ytr = dataset(n_train)
    Xte, yte = dataset(n_test)
    Y = np.eye(10)[ytr]
    readout = RidgeReadout().fit(Xtr, Y)
    pred = np.argmax(readout.predict(Xte), axis=1)
    return float(np.mean(pred == yte))


def main():
    seeds = [0, 1, 2]
    results = {}
    t0 = time.time()
    for variant in VARIANTS:
        narma = [eval_regression(variant, narma10, s) for s in seeds]
        mg = [eval_regression(variant, mackey_glass, s) for s in seeds]
        dig = [eval_digits(variant, s) for s in seeds]
        results[variant] = {
            "narma10_nrmse": [round(v, 4) for v in narma],
            "narma10_mean": round(float(np.mean(narma)), 4),
            "mackey_glass10_nrmse": [round(v, 4) for v in mg],
            "mackey_glass10_mean": round(float(np.mean(mg)), 4),
            "synth_digits_acc": [round(v, 4) for v in dig],
            "synth_digits_mean": round(float(np.mean(dig)), 4),
        }
        print(variant, results[variant], flush=True)
    results["_meta"] = {"seeds": seeds, "seconds": round(time.time() - t0, 1),
                        "note": "synthetic digits are synthetic, not speech"}
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
