"""Capacity check for the class-input gain (BPE bridge, S=16M words).

Is the gain of "in" (oracle word classes at the input) semantic sharing, or extra capacity?
  cap  : plain model with ~1.24x the parameters (d=144 vs d=128: 590k vs 478k params; m(128) ~ 1.24-1.26)
  rand : "inrand", the same input code with randomly permuted classes (same K, same class sizes)
Per-word gains (target word w, nats per occurrence, pooled over seeds):
  G_arm(w) = l_plain(w) - l_arm(w)
If "in" were pure capacity, G_in ~ G_cap word by word (and G_rand ~ G_in). Sharing predicts G_in - G_rand > 0,
concentrated on words that are rare relative to their class (high pooling ratio n_class / n_word).
Noise ceiling: split-half reliability over seeds (seed 0 vs the rest), Spearman-Brown corrected.
usage: python cap_check.py [d=128]
"""
import os, sys, json
import numpy as np

TS = os.path.dirname(os.path.abspath(__file__))
d = int(sys.argv[1]) if len(sys.argv) > 1 else 128
P = np.load(f"{TS}/data/bpe_prep512.npz")
cnt, seg, cls = P["cnt_S16"].astype(float), P["seg_len"], P["cls_oracle"].astype(int)
V = len(cnt)
EDGES = [0, 10, 32, 100, 1000, 10000, 10 ** 12]
NAMES = ["<10", "10-31", "32-99", "100-999", "1k-10k", "10k+"]
DCAP = {64: 72, 128: 144, 256: 288, 512: 576}[d]          # ~1.24x params


def load(arm, dd, seeds=(0, 1, 2)):
    out = {}
    for s in seeds:
        for od in ("runs_bpe512", "runs_width"):
            f = f"{TS}/{od}/words_{arm}_d{dd}_S16_s{s}.npz"
            if os.path.exists(f):
                z = np.load(f); out[s] = (z["out_n"].astype(float), z["out_nll"].astype(float)); break
    return out


R = {"plain": load("plain", d), "in": load("in", d), "rand": load("inrand", d), "cap": load("plain", DCAP)}
print(f"d={d}: seeds available " + ", ".join(f"{k}:{sorted(v)}" for k, v in R.items()) + f"  (cap = plain d{DCAP})")
pp = {}
for k in ("plain", "in", "inrand", "cap"):
    pass


def lw(arm, seeds):
    n = sum(R[arm][s][0] for s in seeds); l = sum(R[arm][s][1] for s in seeds)
    return n, l


def gain(arm, seeds):
    """per-word gain vs plain on the given seeds (paired seeds where available)"""
    sp = [s for s in seeds if s in R["plain"] and s in R[arm]]
    if not sp:
        return None, None
    n, lp = lw("plain", sp); _, la = lw(arm, sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, (lp - la) / n


def wcorr(x, y, w):
    m = np.isfinite(x) & np.isfinite(y) & (w > 0)
    x, y, w = x[m], y[m], w[m]
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


def reliab(arm):
    """split-half reliability of the per-word gain: seed 0 vs the other seeds, Spearman-Brown corrected"""
    s = sorted(set(R["plain"]) & set(R[arm]))
    if len(s) < 2:
        return np.nan
    n1, g1 = gain(arm, s[:1]); n2, g2 = gain(arm, s[1:])
    r = wcorr(g1, g2, np.minimum(n1, n2))
    return 2 * r / (1 + r)


arms = [a for a in ("in", "cap", "rand") if R[a]]
G = {a: gain(a, (0, 1, 2)) for a in arms}
n_all = G["in"][0]
b = np.digitize(cnt, EDGES[1:-1]); multi = seg >= 2

print("\nmean gain over plain, nats per word occurrence (token-weighted), by training count of the target word:")
print(f"  {'bucket':>9} {'share':>6} | " + " | ".join(f"{a:>13}" for a in arms) + "   (single-piece / multi-piece)")
for i, nm in enumerate(NAMES):
    row = []
    for a in arms:
        n, g = G[a]
        cells = []
        for mm in (False, True):
            sel = (b == i) & (multi == mm) & (n > 0)
            cells.append(f"{np.average(g[sel], weights=n[sel]):+.3f}" if sel.any() else "  -   ")
        row.append(" / ".join(cells))
    sh = n_all[b == i].sum() / n_all.sum()
    print(f"  {nm:>9} {sh:6.1%} | " + " | ".join(f"{r:>13}" for r in row))
tot = {a: np.average(np.nan_to_num(G[a][1]), weights=G[a][0]) for a in arms}
print("  total            | " + " | ".join(f"{tot[a]:>+13.4f}" for a in arms))

print("\nper-word profile agreement (n-weighted corr over word types). Gains on disjoint seed halves (seed 0 vs 1,2),")
print("so no plain run is shared between the two sides; ceiling = same-arm half-vs-half corr; disattenuated = r_ab/sqrt(r_aa r_bb)")
H = {a: (gain(a, (0,)), gain(a, (1, 2))) for a in arms}
def hc(a1, a2):
    (n1, g1), (n2, g2) = H[a1][0], H[a2][1]
    (m1, h1), (m2, h2) = H[a1][1], H[a2][0]
    return 0.5 * (wcorr(g1, g2, np.minimum(n1, n2)) + wcorr(h1, h2, np.minimum(m1, m2)))
raa = {a: hc(a, a) for a in arms}
print("  half-vs-half reliability: " + ", ".join(f"{a} {raa[a]:.3f}" for a in arms))
for a1, a2 in (("in", "cap"), ("in", "rand"), ("cap", "rand")):
    if a1 in H and a2 in H:
        r = hc(a1, a2)
        dis = r / np.sqrt(raa[a1] * raa[a2]) if raa[a1] > 0 and raa[a2] > 0 else np.nan
        print(f"  corr(G_{a1}, G_{a2}) = {r:+.3f}   disattenuated {dis:+.2f}")

# sharing signature: gain vs pooling ratio n_class/n_word (how much a word can borrow from its class mates)
ncls = np.bincount(cls, weights=cnt, minlength=cls.max() + 1)
pool = np.log(ncls[cls] / np.maximum(cnt, 1))
logf = np.log(np.maximum(cnt, 1))
print("\nsharing signature: weighted regression of per-word gain on [1, log pooling ratio, log count]")
for a in arms + (["in-rand"] if "rand" in G else []) + (["in-cap"] if "cap" in G else []):
    if a == "in-rand":
        g = G["in"][1] - G["rand"][1]; n = np.minimum(G["in"][0], G["rand"][0])
    elif a == "in-cap":
        g = G["in"][1] - G["cap"][1]; n = np.minimum(G["in"][0], G["cap"][0])
    else:
        n, g = G[a]
    m = np.isfinite(g) & (n > 0)
    X = np.stack([np.ones(m.sum()), pool[m], logf[m]], 1); w = np.sqrt(n[m])
    coef, *_ = np.linalg.lstsq(X * w[:, None], g[m] * w, rcond=None)
    res = g[m] - X @ coef
    cov = np.linalg.inv((X * n[m][:, None]).T @ X) * np.average(res ** 2, weights=n[m]) * n[m].sum() / (m.sum() - 3)
    se = np.sqrt(np.diag(cov))
    print(f"  {a:>8}: const {coef[0]:+.4f}  pool {coef[1]:+.4f} (t={coef[1]/se[1]:+.1f})  logcount {coef[2]:+.4f} (t={coef[2]/se[2]:+.1f})")
