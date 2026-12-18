#!/usr/bin/env python3
"""V8 stats: mean/median/max/catastrophes, paired wins, sign tests,
pre-registered criteria check. Reads benchmarks/results_v8_*.txt."""
import glob, math, statistics
from collections import defaultdict

def load():
    d = defaultdict(dict)  # (variant, task) -> seed -> (test, plain_val, pen)
    for path in sorted(glob.glob("benchmarks/results_v8_*.txt")):
        for line in open(path):
            p = line.split()
            if len(p) >= 8 and p[0] == "V8":
                d[(p[1], p[2])][int(p[3])] = (float(p[4]), float(p[5]), float(p[6]))
    return d

def sign_p(wins, n):
    if n == 0:
        return 1.0
    k = max(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def summ(vals):
    tests = [v[0] for v in vals]
    return dict(n=len(tests), mean=sum(tests) / len(tests),
                median=statistics.median(tests), max=max(tests),
                cat=sum(1 for t in tests if t > 1.0),
                val=sum(v[1] for v in vals) / len(vals))

def main():
    d = load()
    order = ["frozen", "evo11", "evo_ms5", "evo_cv4",
             "cma", "cma_ms5", "cma_cv4"]
    tasks = sorted({t for _, t in d})
    S = {}
    for t in tasks:
        print(f"\n== {t} (test NRMSE) ==")
        print("variant\tn\tmean\tmedian\tmax\tcat>1\tplain_val_mean")
        for v in order:
            if (v, t) not in d:
                continue
            s = summ([d[(v, t)][k] for k in sorted(d[(v, t)])])
            S[(v, t)] = s
            print(f"{v}\t{s['n']}\t{s['mean']:.4f}\t{s['median']:.4f}\t"
                  f"{s['max']:.4f}\t{s['cat']}\t{s['val']:.4f}")
    pairs = [("evo_ms5", "evo11"), ("evo_cv4", "evo11"),
             ("cma_ms5", "cma"), ("cma_cv4", "cma"),
             ("evo_cv4", "evo_ms5"), ("cma_cv4", "cma_ms5"),
             ("cma", "evo11"), ("cma_cv4", "evo_cv4"),
             ("evo11", "frozen"), ("evo_cv4", "frozen"),
             ("cma", "frozen"), ("cma_cv4", "frozen")]
    print("\npaired wins (first beats second, lower test NRMSE)")
    for a, b in pairs:
        cells = []
        for t in tasks:
            da, db = d.get((a, t), {}), d.get((b, t), {})
            seeds = sorted(set(da) & set(db))
            if not seeds:
                cells.append(f"{t}: -"); continue
            wins = sum(1 for s in seeds if da[s][0] < db[s][0])
            cells.append(f"{t}: {wins}/{len(seeds)} p={sign_p(wins, len(seeds)):.4g}")
        print(f"{a} vs {b}\t" + "\t".join(cells))
    if ("evo11", "lorenz") in d:
        print("\nper-seed Lorenz test NRMSE")
        vs = [v for v in order if (v, "lorenz") in d]
        print("seed\t" + "\t".join(vs))
        for seed in sorted(d[("evo11", "lorenz")]):
            print(str(seed) + "\t" + "\t".join(
                f"{d[(v, 'lorenz')][seed][0]:.4f}" if seed in d[(v, "lorenz")]
                else "-" for v in vs))
        print("\nper-seed Lorenz plain val NRMSE (selected theta)")
        print("seed\t" + "\t".join(vs))
        for seed in sorted(d[("evo11", "lorenz")]):
            print(str(seed) + "\t" + "\t".join(
                f"{d[(v, 'lorenz')][seed][1]:.4f}" if seed in d[(v, "lorenz")]
                else "-" for v in vs))
    # Pre-registered criteria (PROTOCOL_V8.md)
    print("\ncriteria check (Lorenz)")
    multi = ["evo_ms5", "cma_ms5", "evo_cv4", "cma_cv4"]
    base = {"evo_ms5": "evo11", "evo_cv4": "evo11",
            "cma_ms5": "cma", "cma_cv4": "cma"}
    def supported(v):
        s, b = S.get((v, "lorenz")), S.get((base[v], "lorenz"))
        return bool(s and b and s["cat"] == 0 and s["mean"] <= b["mean"]
                    and s["median"] <= 1.10 * b["median"]
                    and s["max"] <= b["max"])
    for v in multi:
        if (v, "lorenz") in S:
            s, b = S[(v, "lorenz")], S[(base[v], "lorenz")]
            print(f"{v} vs {base[v]}: cat {s['cat']} (base {b['cat']}), "
                  f"mean {s['mean']:.4f} vs {b['mean']:.4f} "
                  f"({s['mean']/b['mean']:.3f}x), median {s['median']:.4f} vs "
                  f"{b['median']:.4f} ({s['median']/b['median']:.3f}x), "
                  f"max {s['max']:.4f} vs {b['max']:.4f}, "
                  f"supported_conditions={supported(v)}")
    cand = [v for v in multi if (v, "lorenz") in S]
    if cand:
        winner = min(cand, key=lambda v: (S[(v, "lorenz")]["mean"],
                                          S[(v, "lorenz")]["median"],
                                          0 if v.endswith("cv4") else 1,
                                          0 if v.startswith("evo") else 1))
        print(f"winner (lowest Lorenz mean): {winner}, "
              f"matched baseline: {base[winner]}")
        for t in ["narma", "memory"]:
            if (winner, t) in S and (base[winner], t) in S:
                s, b = S[(winner, t)], S[(base[winner], t)]
                print(f"sanity {t}: winner mean {s['mean']:.4f} vs base "
                      f"{b['mean']:.4f} ({s['mean']/b['mean']:.3f}x), "
                      f"median {s['median']:.4f} vs {b['median']:.4f}, "
                      f"cat {s['cat']}, pass={s['mean'] <= 1.10*b['mean'] and s['cat']==0}")

if __name__ == "__main__":
    main()
