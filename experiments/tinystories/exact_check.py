"""Exact prefix-word table vs class code (BPE bridge).

Arms (all add to the token embedding at every piece, keyed on the causal prefix word = the dictionary word spelled
by the current word's pieces so far):
  in      : C[class(pref)]                 K=64 oracle classes, +K*d params
  inexact : X[pref]                        one row per word type (V=4096), +(V+1)*d params, no sharing
  inexcls : X[pref] + C[class(pref)]       exact identity plus the class code
  inexcls - inexact isolates statistical sharing on top of identity. Goodman (2001) found n-gram cluster gains on
  top of word models shrink with data; S in {1,4,16} (M words) is the data axis.
Part 1: test nats/word by (S, d, arm), seed-paired deltas vs plain.
Part 2: gain per target-word count bucket (single-piece / multi-piece), pooled over seeds, for one (d, S).
usage: python exact_check.py [d=128] [S=16]
"""
import os, sys, json
import numpy as np

TS = os.path.dirname(os.path.abspath(__file__))
OD = f"{TS}/runs_bpe512"
ARMS = ["plain", "in", "intrain", "inrand", "inexact", "inexcls"]


def res(arm, d, S, s):
    f = f"{OD}/res_{arm}_d{d}_S{S}_s{s}.json"
    return json.load(open(f)) if os.path.exists(f) else None


print("Part 1: test nats/word, mean over seeds [n]; delta = seed-paired mean difference vs plain (+- sd over seeds)")
for S in (16, 4, 1):
    for d in (64, 128):
        pl = {s: res("plain", d, S, s) for s in (0, 1, 2)}
        if not any(pl.values()):
            continue
        line = []
        for a in ARMS:
            r = {s: res(a, d, S, s) for s in (0, 1, 2)}
            r = {s: v for s, v in r.items() if v}
            if not r:
                continue
            m = np.mean([v["test_nll"] for v in r.values()])
            dl = [r[s]["test_nll"] - pl[s]["test_nll"] for s in r if pl.get(s)]
            p = next(iter(r.values()))["params"]
            txt = f"{a} {m:.4f}[{len(r)}]"
            if a != "plain" and dl:
                txt += f" {np.mean(dl):+.4f}+-{np.std(dl, ddof=1) if len(dl) > 1 else 0:.4f}"
            line.append(txt + f" ({p / 1e3:.0f}k)")
        print(f"  S{S:<2} d{d:<3} " + " | ".join(line))

d = int(sys.argv[1]) if len(sys.argv) > 1 else 128
S = int(sys.argv[2]) if len(sys.argv) > 2 else 16
P = np.load(f"{TS}/data/bpe_prep512.npz")
cnt, seg = P[f"cnt_S{S}"].astype(float), P["seg_len"]
EDGES = [0, 10, 32, 100, 1000, 10000, 10 ** 12]
NAMES = ["<10", "10-31", "32-99", "100-999", "1k-10k", "10k+"]


def load(arm):
    out = {}
    for s in (0, 1, 2):
        f = f"{OD}/words_{arm}_d{d}_S{S}_s{s}.npz"
        if os.path.exists(f):
            z = np.load(f); out[s] = (z["out_n"].astype(float), z["out_nll"].astype(float))
    return out


R = {a: load(a) for a in ARMS}
R = {a: v for a, v in R.items() if v}


def gain(a, ref="plain"):
    sp = sorted(set(R[ref]) & set(R[a]))
    if not sp:
        return None
    n = sum(R[ref][s][0] for s in sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, (sum(R[ref][s][1] for s in sp) - sum(R[a][s][1] for s in sp)) / n, len(sp)


cols = [(a, "plain") for a in ("in", "inrand", "inexact", "inexcls") if a in R]
if "inexact" in R and "inexcls" in R:
    cols.append(("inexcls", "inexact"))
if "inexact" in R and "in" in R:
    cols.append(("inexact", "in"))
G = {c: gain(*c) for c in cols}
G = {c: v for c, v in G.items() if v}
b = np.digitize(cnt, EDGES[1:-1]); multi = seg >= 2
n_all = R["plain"][0][0] if R["plain"] else None
print(f"\nPart 2 (d={d}, S={S}): mean gain, nats per target-word occurrence, by training count (single / multi-piece)")
print(f"  {'bucket':>9} {'share':>6} | " + " | ".join(f"{a + ' vs ' + r + f' [{G[(a, r)][2]}]':>21}" for a, r in G))
for i, nm in enumerate(NAMES):
    row = []
    for c in G:
        n, g, _ = G[c]
        cells = []
        for mm in (False, True):
            sel = (b == i) & (multi == mm) & (n > 0)
            cells.append(f"{np.average(g[sel], weights=n[sel]):+.3f}" if sel.any() else "  -   ")
        row.append(" / ".join(cells))
    sh = n_all[b == i].sum() / n_all.sum()
    print(f"  {nm:>9} {sh:6.1%} | " + " | ".join(f"{r:>21}" for r in row))
print("  total            | " + " | ".join(f"{np.average(np.nan_to_num(G[c][1]), weights=G[c][0]):>+21.4f}" for c in G))
