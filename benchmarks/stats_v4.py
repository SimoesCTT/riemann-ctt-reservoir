import collections, math, sys
data=collections.defaultdict(dict)
for line in open(sys.argv[1]):
    p=line.split()
    if len(p)==5: data[(p[1],p[2])][int(p[3])]=float(p[4])
def mean_ci(v):
    n=len(v); m=sum(v)/n; sd=(sum((x-m)**2 for x in v)/(n-1))**.5
    return m, 1.96*sd/math.sqrt(n)
def sign_p(w,l):
    n=w+l
    if n==0: return 1.0
    k=min(w,l); return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
keys=sorted(data)
for k in keys:
    v=[data[k][s] for s in sorted(data[k])]; m,ci=mean_ci(v)
    print(f"{k[0]:20s} {k[1]:10s} {m:.4f} +- {ci:.4f}  n={len(v)}")
print("\nPaired (first vs second; wins = first better):")
pairs=[("gamma_s25","gamma_s1"),("gamma_s25","gamma_s24"),("gamma_s25","shuffled_s25"),
 ("gamma_s25","log_s25"),("gamma_s25","randomlog_s25"),("gamma_s25","esn"),
 ("gamma_s25","gamma_s25_osc"),("gamma_s25","gamma_s25_field"),("gamma_s25","gamma_s25_noquad"),
 ("log_s25","esn")]
tasks=sorted({k[1] for k in keys})
higher_better = sys.argv[1].endswith("aud.txt")
for a,b in pairs:
    for t in tasks:
        if (a,t) not in data or (b,t) not in data: continue
        ds=[];w=l=0
        for s in sorted(data[(a,t)]):
            d=data[(a,t)][s]-data[(b,t)][s]; ds.append(d)
            better = d>1e-9 if higher_better else d<-1e-9
            worse = d<-1e-9 if higher_better else d>1e-9
            w+=better; l+=worse
        m,ci=mean_ci(ds)
        print(f"{a} vs {b} {t}: diff {m:+.4f} +- {ci:.4f} wins {w}/{w+l} sign_p={sign_p(w,l):.4g}")
