#!/usr/bin/env python3
"""V11 stats: paired comparison vs single_fixed, gate per PROTOCOL_V11."""
import glob, math, statistics, sys
from collections import Counter, defaultdict

def load(pattern):
    d = defaultdict(dict); lam = defaultdict(dict)
    for fn in glob.glob(pattern):
        for line in open(fn):
            p = line.split()
            if len(p) != 7 or p[0] != "V11":
                continue
            _, stage, variant, task, seed, test, l = p
            d[(stage, task, variant)][int(seed)] = float(test)
            lam[(stage, task, variant)][int(seed)] = float(l)
    return d, lam

def sign_p(wins, n):
    if n == 0: return 1.0
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)

def report(d, lam, stage):
    tasks = sorted({t for (s, t, v) in d if s == stage})
    variants = ["single_fixed", "lamsel", "ens4", "ens4_lamsel",
                "ens4_median", "ens4_lamsel_median"]
    print(f"== stage {stage} ==")
    summary = {}
    for task in tasks:
        base = d.get((stage, task, "single_fixed"), {})
        print(f"-- {task} (n={len(base)}) --")
        for v in variants:
            vals = d.get((stage, task, v), {})
            if not vals: continue
            xs = [vals[s] for s in sorted(vals)]
            wins = sum(1 for s in vals if s in base and vals[s] < base[s])
            summary[(task, v)] = dict(mean=statistics.mean(xs),
                median=statistics.median(xs), max=max(xs),
                cat=sum(1 for x in xs if x > 1.0), wins=wins, n=len(xs))
            print(f"{v:14s} mean={statistics.mean(xs):.4f} med={statistics.median(xs):.4f} "
                  f"max={max(xs):.4f} cat={summary[(task,v)]['cat']}/{len(xs)} "
                  f"wins_vs_base={wins}/{len(xs)} p={sign_p(wins,len(xs)):.4f} "
                  f"mean_ratio={statistics.mean(xs)/statistics.mean(base.values()):.4f}")
        if (stage, task, "lamsel") in lam:
            print("   lamsel chosen lambdas:",
                  dict(sorted(Counter(lam[(stage, task, 'lamsel')].values()).items())))
    return summary

def gate_a(s, cands=("lamsel", "ens4")):
    for cand in cands:
        L, B = s[("lorenz", cand)], s[("lorenz", "single_fixed")]
        checks = {
            "lorenz_mean<=0.95x": L["mean"] <= 0.95 * B["mean"],
            "lorenz_median<=base": L["median"] <= B["median"],
            "lorenz_max<=base": L["max"] <= B["max"],
            "lorenz_wins>=12": L["wins"] >= 12,
            "no_catastrophes": all(s[(t, cand)]["cat"] == 0 for t in
                                   ["lorenz", "narma", "mackey", "memory"]),
            "other_means<=1.05x": all(
                s[(t, cand)]["mean"] <= 1.05 * s[(t, "single_fixed")]["mean"]
                for t in ["narma", "mackey", "memory"]),
        }
        print(f"GATE A {cand}: {'PASS' if all(checks.values()) else 'FAIL'} {checks}")

def gate_b(s, cand):
    L, B = s[("lorenz", cand)], s[("lorenz", "single_fixed")]
    checks = {
        "lorenz_mean<=base": L["mean"] <= B["mean"],
        "lorenz_median<=1.10x": L["median"] <= 1.10 * B["median"],
        "lorenz_max<=base": L["max"] <= B["max"],
        "no_catastrophes": all(s[(t, cand)]["cat"] == 0 for t in s_tasks(s)),
        "sanity_means<=1.10x": all(
            s[(t, cand)]["mean"] <= 1.10 * s[(t, "single_fixed")]["mean"]
            for t in ["narma", "memory"] if (t, cand) in s),
    }
    print(f"GATE B {cand}: {'PASS' if all(checks.values()) else 'FAIL'} {checks}")

def s_tasks(s):
    return sorted({t for (t, v) in s})

if __name__ == "__main__":
    import os
    d, lam = load(os.environ.get("V11_PATTERN", "benchmarks/results_v11_*.txt"))
    if any(s == "frozen" for (s, t, v) in d):
        gate_a(report(d, lam, "frozen"),
               tuple(os.environ.get("V11_GATE", "lamsel,ens4").split(",")))
    if any(s == "evo" for (s, t, v) in d):
        s = report(d, lam, "evo")
        for cand in sys.argv[1:] or ["lamsel", "ens4"]:
            gate_b(s, cand)
