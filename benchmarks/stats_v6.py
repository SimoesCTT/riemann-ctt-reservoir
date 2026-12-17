#!/usr/bin/env python3
"""V6 stats: means, 95% CI, paired wins + exact two-sided sign tests."""
import math, statistics, collections, sys

def load(path, tag):
    d = {}  # (variant, task, seed) -> (test, transfer, val)
    for line in open(path):
        p = line.split()
        if len(p) >= 6 and p[0] == tag:
            v, t, s = p[1], p[2], int(p[3])
            vals = [float(x) for x in p[4:7]]
            while len(vals) < 3: vals.append(0.0)
            d[(v, t, s)] = tuple(vals)
    return d

def sign_p(wins, n):
    if n == 0: return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)

def paired(d, a, b, task, idx=0, seeds=None):
    ss = seeds or sorted({s for (v, t, s) in d if v == a and t == task}
                          & {s for (v, t, s) in d if v == b and t == task})
    wins = sum(1 for s in ss if d[(a, task, s)][idx] < d[(b, task, s)][idx])
    return wins, len(ss), sign_p(wins, len(ss))

def table(d, variants, tasks, idx=0, label="test"):
    print(f"== {label} NRMSE mean (95% CI), n seeds ==")
    for t in tasks:
        print(f"-- {t}")
        for v in variants:
            vals = [d[(v, t, s)][idx] for s in sorted({s for (vv, tt, s) in d if vv == v and tt == t})]
            if not vals: continue
            m = statistics.mean(vals)
            ci = 1.96 * statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0
            print(f"  {v:14s} {m:.4f} +- {ci:.4f}  n={len(vals)}")

if __name__ == "__main__":
    osc = load("benchmarks/results_v6_osc.txt", "V6OSC")
    tasks = ["narma", "mackey", "lorenz", "memory"]
    variants = ["frozen_osc", "frozen_full", "train_gamma", "spsa", "nes",
                "evo11", "phase_evo", "global_evo", "random", "spsa_log"]
    table(osc, variants, tasks, 0, "Phase A osc test")
    table(osc, [v for v in variants if v not in ("frozen_osc",)], tasks, 1,
          "Phase A transfer-to-full test (frozen_full row = frozen full)")
    print("\n== Paired wins (osc test): method vs frozen_osc / vs random / vs train_gamma ==")
    for v in ["spsa", "nes", "evo11", "phase_evo", "global_evo", "random", "spsa_log"]:
        for t in tasks:
            w1 = paired(osc, v, "frozen_osc", t)
            w2 = paired(osc, v, "random", t) if v != "random" else (0, 0, 1)
            w3 = paired(osc, v, "train_gamma", t)
            print(f"  {v:12s} {t:7s} vs frozen_osc {w1[0]}/{w1[1]} p={w1[2]:.4g} | "
                  f"vs random {w2[0]}/{w2[1]} p={w2[2]:.4g} | vs train {w3[0]}/{w3[1]} p={w3[2]:.4g}")
    print("\n== Paired wins (transfer): method theta on full vs frozen_full ==")
    for v in ["spsa", "nes", "evo11", "phase_evo", "global_evo", "random", "spsa_log"]:
        for t in tasks:
            w = paired(osc, v, "frozen_full", t, idx=1)
            print(f"  {v:12s} {t:7s} transfer vs frozen_full {w[0]}/{w[1]} p={w[2]:.4g}")
    print("\n== Val vs test (osc, mean val NRMSE -> mean test NRMSE) ==")
    for v in ["spsa", "nes", "evo11", "phase_evo", "global_evo", "random", "spsa_log"]:
        for t in tasks:
            ss = sorted({s for (vv, tt, s) in osc if vv == v and tt == t})
            if not ss: continue
            mv = statistics.mean(osc[(v, t, s)][2] for s in ss)
            mt = statistics.mean(osc[(v, t, s)][0] for s in ss)
            print(f"  {v:12s} {t:7s} val={mv:.4f} test={mt:.4f}")
    try:
        full = load("benchmarks/results_v6_full.txt", "V6FULL")
    except FileNotFoundError:
        sys.exit(0)
    if full:
        # merge frozen_full from osc file for pairing (same seeds 131-140 subset)
        merged = dict(full)
        for (v, t, s), val in osc.items():
            if v == "frozen_full": merged[(v, t, s)] = val
        table(merged, ["frozen_full", "spsa", "evo11", "random"], tasks, 0,
              "Phase B full-reservoir test")
        print("\n== Paired wins (Phase B full): vs frozen_full / vs random ==")
        for v in ["spsa", "evo11", "random"]:
            for t in tasks:
                w1 = paired(merged, v, "frozen_full", t)
                w2 = paired(merged, v, "random", t) if v != "random" else (0, 0, 1)
                print(f"  {v:8s} {t:7s} vs frozen_full {w1[0]}/{w1[1]} p={w1[2]:.4g} | "
                      f"vs random {w2[0]}/{w2[1]} p={w2[2]:.4g}")
