#!/usr/bin/env python3
"""Stats for frozen ablation (PROTOCOL_ABLATION.md).
Reads benchmarks/results_ablation_<task>.txt rows:
ABL frozen <variant> <task> <seed> <test_nrmse> <lambda>
Prints per-task arm summaries, paired comparisons vs single_fixed,
factorial credit decomposition, and bigger vs ens4_lamsel.
"""
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ARMS = ["single_fixed", "single_lamsel", "ens4_fixed", "ens4_lamsel", "bigger_lamsel"]
TASKS = ["lorenz", "narma", "mackey", "memory"]
ROOT = Path(__file__).resolve().parent


def load():
    data = defaultdict(dict)  # (task, arm) -> seed -> (nrmse, lambda)
    for task in TASKS:
        p = ROOT / f"results_ablation_{task}.txt"
        for line in p.read_text().splitlines():
            f = line.split()
            if len(f) != 7 or f[0] != "ABL":
                continue
            _, _, arm, t, seed, test, lam = f
            assert t == task
            data[(t, arm)][int(seed)] = (float(test), float(lam))
    return data


def p90(vals):
    s = sorted(vals)
    return s[math.ceil(0.9 * len(s)) - 1]


def sign_p(wins, losses):
    """Exact two-sided sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(data, task, arm, ref):
    seeds = sorted(set(data[(task, arm)]) & set(data[(task, ref)]))
    a = [data[(task, arm)][s][0] for s in seeds]
    b = [data[(task, ref)][s][0] for s in seeds]
    wins = sum(1 for x, y in zip(a, b) if x < y)
    losses = sum(1 for x, y in zip(a, b) if x > y)
    return {
        "n": len(seeds), "mean": st.mean(a), "ref_mean": st.mean(b),
        "ratio": st.mean(a) / st.mean(b), "wins": wins, "losses": losses,
        "ties": len(seeds) - wins - losses, "p": sign_p(wins, losses),
        "median": st.median(a), "ref_median": st.median(b),
        "p90": p90(a), "ref_p90": p90(b), "max": max(a), "ref_max": max(b),
        "cat": sum(1 for x in a if x > 1.0),
        "ref_cat": sum(1 for x in b if x > 1.0),
        "nonfinite": sum(1 for x in a if not math.isfinite(x)),
    }


def main():
    data = load()
    for task in TASKS:
        print(f"\n== {task} ==")
        for arm in ARMS:
            vals = [v[0] for v in data[(task, arm)].values()]
            lams = [v[1] for v in data[(task, arm)].values()]
            print(f"{arm:15s} n={len(vals)} mean={st.mean(vals):.4f} "
                  f"median={st.median(vals):.4f} p90={p90(vals):.4f} "
                  f"max={max(vals):.4f} cat={sum(1 for x in vals if x > 1.0)} "
                  f"lam_med={st.median(lams):.6g}")
        for arm in ARMS[1:]:
            r = paired(data, task, arm, "single_fixed")
            print(f"  {arm} vs single_fixed: ratio={r['ratio']:.3f} "
                  f"wins={r['wins']}/{r['n']} p={r['p']:.4g} "
                  f"max {r['max']:.4f} vs {r['ref_max']:.4f} cat {r['cat']} vs {r['ref_cat']}")
        r = paired(data, task, "bigger_lamsel", "ens4_lamsel")
        print(f"  bigger_lamsel vs ens4_lamsel: ratio={r['ratio']:.3f} "
              f"wins={r['wins']}/{r['n']} p={r['p']:.4g} "
              f"max {r['max']:.4f} vs {r['ref_max']:.4f} cat {r['cat']} vs {r['ref_cat']}")
        # Factorial decomposition on log mean NRMSE:
        # ensembling effect, lambda effect, interaction.
        m = {arm: math.log(st.mean([v[0] for v in data[(task, arm)].values()]))
             for arm in ARMS[:4]}
        ens_eff = 0.5 * ((m["ens4_fixed"] - m["single_fixed"]) +
                         (m["ens4_lamsel"] - m["single_lamsel"]))
        lam_eff = 0.5 * ((m["single_lamsel"] - m["single_fixed"]) +
                         (m["ens4_lamsel"] - m["ens4_fixed"]))
        inter = (m["ens4_lamsel"] - m["ens4_fixed"]) - (m["single_lamsel"] - m["single_fixed"])
        total = m["ens4_lamsel"] - m["single_fixed"]
        print(f"  factorial log-mean: total={total:.3f} ensembling={ens_eff:.3f} "
              f"lambda={lam_eff:.3f} interaction={inter:.3f}")


if __name__ == "__main__":
    main()
