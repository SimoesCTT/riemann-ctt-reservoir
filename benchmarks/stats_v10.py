import statistics as st
from math import comb
rows={}
for line in open('benchmarks/results_v10_lorenz.txt'):
    p=line.split(); rows.setdefault(p[1],{})[int(p[3])]=(float(p[4]),float(p[5]))
order=['frozen','evo11','evo_ro','cma','cma_ro']
for v in order:
    t=[rows[v][s][0] for s in sorted(rows[v])]
    print(f"{v:8s} n={len(t)} mean={st.mean(t):.4f} median={st.median(t):.4f} max={max(t):.4f} cat={sum(x>1 for x in t)} plainval_mean={st.mean(rows[v][s][1] for s in rows[v]):.4f}")
def sign(a,b):
    seeds=sorted(rows[a]); w=sum(rows[a][s][0]<rows[b][s][0] for s in seeds); n=len(seeds)
    k=min(w,n-w); p=min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
    print(f"{a} vs {b}: wins {w}/{n} p={p:.3f} mean_diff={st.mean(rows[a][s][0]-rows[b][s][0] for s in seeds):+.4f}")
for a,b in [('evo_ro','evo11'),('cma_ro','cma'),('evo11','frozen'),('evo_ro','frozen'),('cma','evo11')]: sign(a,b)
print('seed '+' '.join(f"{v:>7s}" for v in order))
for s in sorted(rows['frozen']):
    print(s, ' '.join(f"{rows[v][s][0]:7.3f}" for v in order))
