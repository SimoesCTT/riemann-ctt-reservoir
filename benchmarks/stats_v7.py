#!/usr/bin/env python3
"""V7 stats: means, paired wins, exact two-sided sign tests."""
import math, statistics
from collections import defaultdict

def load():
    d = defaultdict(dict)  # (variant, task) -> seed -> (test, val)
    for path, tag in [("benchmarks/results_v7_full.txt", "V7FULL"),
                      ("benchmarks/results_v7_rnn.txt", "V7RNN")]:
        try:
            lines = open(path).read().splitlines()
        except FileNotFoundError:
            continue
        for line in lines:
            p = line.split()
            if len(p) >= 6 and p[0] == tag:
                d[(p[1], p[2])][int(p[3])] = (float(p[4]), float(p[5]))
    return d

def sign_p(wins, n):
    if n == 0:
        return 1.0
    k = max(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def main():
    d = load()
    tasks = ["narma", "mackey", "lorenz", "memory"]
    variants = sorted({v for v, _ in d})
    print("mean test NRMSE (val in brackets)")
    print("variant\t" + "\t".join(tasks))
    for v in variants:
        row = []
        for t in tasks:
            vals = list(d.get((v, t), {}).values())
            if vals:
                row.append(f"{sum(x[0] for x in vals)/len(vals):.4f}/"
                           f"med{statistics.median(x[0] for x in vals):.4f} "
                           f"(val {sum(x[1] for x in vals)/len(vals):.4f}) n={len(vals)}")
            else:
                row.append("-")
        print(v + "\t" + "\t".join(row))
    pairs = [("cma", "evo11"), ("cma", "random"), ("evo11", "random"),
             ("evo11", "frozen_full"), ("cma", "frozen_full"),
             ("evo11", "lstm"), ("evo11", "gru"),
             ("cma", "lstm"), ("cma", "gru"),
             ("frozen_full", "lstm"), ("frozen_full", "gru"),
             ("lstm", "gru")]
    print("\npaired wins (first beats second, lower NRMSE)")
    for a, b in pairs:
        cells = []
        for t in tasks:
            da, db = d.get((a, t), {}), d.get((b, t), {})
            seeds = sorted(set(da) & set(db))
            if not seeds:
                cells.append("-"); continue
            wins = sum(1 for s in seeds if da[s][0] < db[s][0])
            cells.append(f"{wins}/{len(seeds)} p={sign_p(wins, len(seeds)):.4g}")
        print(f"{a} vs {b}\t" + "\t".join(cells))

if __name__ == "__main__":
    main()
