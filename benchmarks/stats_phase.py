#!/usr/bin/env python3
"""Stats for phase-weightless benchmark. Protocol: PROTOCOL_PHASE_WEIGHTLESS.md"""
import collections, math, statistics, sys
from math import comb

path = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results_phase_weightless.txt"
data = collections.defaultdict(dict)  # (task, variant) -> seed -> (test, train)
for line in open(path):
    p = line.split()
    if len(p) != 6 or p[0] != "PW":
        continue
    _, variant, task, seed, test, train = p
    data[(task, variant)][int(seed)] = (float(test), float(train))

tasks = ["narma", "mackey", "lorenz", "memory"]
variants = ["frozen_full", "osc_ridge", "re_ridge", "phase_random", "phase_raw",
            "phase_unit", "phase_std", "phase_raw_q2", "phase_raw_q3", "phase_raw_q4",
            "phase_unit_all", "sign96", "phase_freqcodebook", "phase_sel_es",
            "phase_pool_sel_es", "w4_96"]

def sign_p(wins, n):
    if n == 0:
        return float("nan")
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)

for task in tasks:
    print(f"\n== {task} (test NRMSE, seeds 233-242) ==")
    print(f"{'variant':<20} {'mean':>7} {'median':>7} {'max':>7} {'cat>1':>5} {'train':>7} {'x_frozen':>8} {'x_osc':>6}")
    fmean = statistics.mean(v[0] for v in data[(task, "frozen_full")].values())
    omean = statistics.mean(v[0] for v in data[(task, "osc_ridge")].values())
    for var in variants:
        d = data.get((task, var), {})
        if not d:
            print(f"{var:<20} MISSING")
            continue
        tests = [d[s][0] for s in sorted(d)]
        trains = [d[s][1] for s in sorted(d)]
        m = statistics.mean(tests)
        print(f"{var:<20} {m:7.3f} {statistics.median(tests):7.3f} {max(tests):7.3f} "
              f"{sum(t > 1.0 for t in tests):5d} {statistics.mean(trains):7.3f} "
              f"{m/fmean:8.2f} {m/omean:6.2f}  n={len(tests)}")

print("\n== paired wins (test NRMSE lower) ==")
for task in tasks:
    for a, b in [("phase_raw", "phase_random"), ("phase_pool_sel_es", "phase_random"),
                 ("phase_raw", "osc_ridge"), ("phase_pool_sel_es", "frozen_full"),
                 ("phase_pool_sel_es", "w4_96"), ("phase_raw_q4", "sign96")]:
        da, db = data.get((task, a), {}), data.get((task, b), {})
        seeds = sorted(set(da) & set(db))
        wins = sum(da[s][0] < db[s][0] for s in seeds)
        print(f"{task:<8} {a} vs {b}: {wins}/{len(seeds)} p={sign_p(wins, len(seeds)):.3g}")

print("\n== per-seed test NRMSE: frozen_full / phase_raw / phase_pool_sel_es / w4_96 ==")
for task in tasks:
    for s in range(233, 243):
        row = []
        for var in ["frozen_full", "phase_raw", "phase_pool_sel_es", "w4_96"]:
            d = data.get((task, var), {})
            row.append(f"{d[s][0]:.3f}" if s in d else "  -  ")
        print(f"{task:<8} {s} " + " ".join(row))
