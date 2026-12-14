# m(N) for the BPE bridge: L_plain(mN) = L_arm(N) at S=16M words, plus equal-step val gaps.
# Usage (on the run host): python bpe_width_m.py  (reads runs_bpe512/ and runs_width/ res_*.json)
import json,glob,numpy as np
R={}
for p in ('runs_bpe512','runs_width'):
    for f in glob.glob(p+'/res_*.json'):
        r=json.load(open(f))
        if r['S']==16 and r['variant'] in('plain','in','both'): R[(r['variant'],r['d'],r['seed'])]=r
ds=sorted({k[1] for k in R}); NP={d:R[('plain',d,0)]['params'] for d in ds}
print('run stats (S16): arm d seed  test  best_step/steps  patience-limited?')
for k in sorted(R, key=lambda k:(k[1],k[0],k[2])):
    r=R[k]; print(f'  {k[0]:5} d{k[1]:<3} s{k[2]}  {r["test_nll"]:.4f}  {r["best_step"]:>6}/{r["steps"]:<6}', 'MAX' if r['steps']>=60000 else '')
def mtab(Rs,arm):
    lp={d:np.mean([Rs[('plain',d,s)] for s in range(3) if ('plain',d,s) in Rs]) for d in ds}
    x=np.log([NP[d] for d in ds]); y=np.array([lp[d] for d in ds])   # y decreasing in x
    out={}
    for d in ds:
        v=[Rs[(arm,d,s)] for s in range(3) if (arm,d,s) in Rs]
        if not v: continue
        L=np.mean(v)
        if L>=y[0]: xe=x[0]+(L-y[0])/(y[1]-y[0])*(x[1]-x[0])
        elif L<=y[-1]: xe=x[-1]+(L-y[-1])/(y[-1]-y[-2])*(x[-1]-x[-2])   # extrapolate last segment
        else:
            i=np.nonzero(y<=L)[0][0]; xe=x[i-1]+(y[i-1]-L)/(y[i-1]-y[i])*(x[i]-x[i-1])
        out[d]=np.exp(xe-np.log(NP[d]))
    return out
T={k:r['test_nll'] for k,r in R.items()}
rng=np.random.default_rng(0)
for arm in('in','both'):
    m0=mtab(T,arm); B={d:[] for d in m0}
    for b in range(2000):
        Tb={}
        for (a,d) in {(k[0],k[1]) for k in T}:
            ss=[s for s in range(3) if (a,d,s) in T]; pick=rng.choice(ss,len(ss))
            for j,s in enumerate(pick): Tb[(a,d,j)]=T[(a,d,s)]
        for d,v in mtab(Tb,arm).items(): B[d].append(v)
    print(f'\nm(N) for {arm}:  L_plain(mN)=L_{arm}(N), 68% bootstrap over seeds')
    for d in m0:
        lo,hi=np.percentile(B[d],[16,84]); dl=[T[(arm,d,s)]-T[('plain',d,s)] for s in range(3) if (arm,d,s) in T and ('plain',d,s) in T]
        print(f'  d{d:<3} N={NP[d]:>8}  m={m0[d]:.2f} [{lo:.2f},{hi:.2f}]   paired dL/word {np.mean(dl):+.3f} (n={len(dl)}: {", ".join(f"{x:+.3f}" for x in dl)})')
print('\nequal-step val gap (nats/piece, arm-plain), mean over last common 20% of steps:')
for arm in ('in','both'):
    for d in ds:
        g=[]
        for s in range(3):
            if (arm,d,s) in R and ('plain',d,s) in R:
                p={c[0]:c[2] for c in R[('plain',d,s)]['curve']}; a={c[0]:c[2] for c in R[(arm,d,s)]['curve']}
                com=sorted(set(p)&set(a)); tail=com[int(.8*len(com)):]
                g.append(np.mean([a[t]-p[t] for t in tail]))
        if g: print(f'  {arm:5} d{d:<3} {np.mean(g):+.4f}  ({", ".join(f"{x:+.4f}" for x in g)})')
