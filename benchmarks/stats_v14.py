#!/usr/bin/env python3
"""V14 stats: ens4_lamsel vs single_fixed, revised tail gate
per PROTOCOL_V14.md (written before V14 seeds ran)."""
import glob, math, os, statistics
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

def p90(xs):
    s = sorted(xs)
    return s[math.ceil(0.9 * len(s)) - 1]

def report(d, lam, stage):
    tasks = sorted({t for (s, t, v) in d if s == stage})
    variants = ["single_fixed", "lamsel", "ens4", "ens4_lamsel",
                "ens4_median", "ens4_lamsel_median"]
    print(f"== stage {stage} ==")
    summary = {}
    for task in tasks:
        base = d.get((stage, task, "single_fixed"), {})
        print(f"-- {task} (n={len(base)}, seeds {min(base)}-{max(base)}) --")
        for v in variants:
            vals = d.get((stage, task, v), {})
            if not vals: continue
            xs = [vals[s] for s in sorted(vals)]
            wins = sum(1 for s in vals if s in base and vals[s] < base[s])
            summary[(task, v)] = dict(
                mean=statistics.mean(xs), median=statistics.median(xs),
                p90=p90(xs), max=max(xs),
                cat=sum(1 for x in xs if x > 1.0), wins=wins, n=len(xs))
            print(f"{v:20s} mean={statistics.mean(xs):.4f} med={statistics.median(xs):.4f} "
                  f"p90={p90(xs):.4f} max={max(xs):.4f} cat={summary[(task,v)]['cat']}/{len(xs)} "
                  f"wins_vs_base={wins}/{len(xs)} p={sign_p(wins,len(xs)):.4f} "
                  f"mean_ratio={statistics.mean(xs)/statistics.mean(base.values()):.4f}")
        if (stage, task, "lamsel") in lam:
            print("   lamsel chosen lambdas (member 1):",
                  dict(sorted(Counter(lam[(stage, task, 'lamsel')].values()).items())))
    return summary

def gate_a(s, cand="ens4_lamsel"):
    L, B = s[("lorenz", cand)], s[("lorenz", "single_fixed")]
    checks = {
        "lorenz_mean<=0.95x": L["mean"] <= 0.95 * B["mean"],
        "lorenz_median<=base": L["median"] <= B["median"],
        "lorenz_p90<=base": L["p90"] <= B["p90"],
        "lorenz_max<=1.05x": L["max"] <= 1.05 * B["max"],
        "lorenz_wins>=12": L["wins"] >= 12,
        "no_catastrophes": all(s[(t, cand)]["cat"] == 0 for t in
                               ["lorenz", "narma", "mackey", "memory"]),
        "other_means<=1.05x": all(
            s[(t, cand)]["mean"] <= 1.05 * s[(t, "single_fixed")]["mean"]
            for t in ["narma", "mackey", "memory"]),
    }
    print(f"GATE A {cand}: {'PASS' if all(checks.values()) else 'FAIL'} {checks}")
    return all(checks.values())

def gate_b(s, cand="ens4_lamsel"):
    L, B = s[("lorenz", cand)], s[("lorenz", "single_fixed")]
    tasks = sorted({t for (t, v) in s})
    checks = {
        "lorenz_mean<=base": L["mean"] <= B["mean"],
        "lorenz_median<=1.10x": L["median"] <= 1.10 * B["median"],
        "lorenz_p90<=1.05x": L["p90"] <= 1.05 * B["p90"],
        "lorenz_max<=1.05x": L["max"] <= 1.05 * B["max"],
        "no_catastrophes": all(s[(t, cand)]["cat"] == 0 for t in tasks),
        "sanity_means<=1.10x": all(
            s[(t, cand)]["mean"] <= 1.10 * s[(t, "single_fixed")]["mean"]
            for t in ["narma", "memory"] if (t, cand) in s),
    }
    print(f"GATE B {cand}: {'PASS' if all(checks.values()) else 'FAIL'} {checks}")
    return all(checks.values())

if __name__ == "__main__":
    d, lam = load(os.environ.get("V14_PATTERN", "benchmarks/results_v14_*.txt"))
    if any(s == "frozen" for (s, t, v) in d):
        gate_a(report(d, lam, "frozen"))
    if any(s == "evo" for (s, t, v) in d):
        gate_b(report(d, lam, "evo"))
