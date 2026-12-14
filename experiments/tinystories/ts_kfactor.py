"""Data-multiplier k of the class prior, measured word by word.

Idea. The training subsets are nested (first S M tokens of one shuffled corpus), so a fixed word w is seen
n_w(S) ~ S * f_w times at S in {1, 4, 16}M: the plain model's loss on a FIXED set of words, measured at the three S,
is that word set's learning curve in n. The class prior is worth a data multiplier k at S if
        L_plain(W, k*S) = L_oracle(W, S),
i.e. the oracle at S is as good on those words as the plain model with k times more data. Words are grouped by
their full-corpus frequency (525M tokens), e = expected count per 1M training tokens, so that the groups are the
same words at every S and are not selected on the noisy subset count (no regression-to-the-mean bias).
L_plain(W, .) is interpolated linearly in log S between the three subsets; beyond 16M it is extrapolated with the
last segment and flagged. Linear interpolation of a convex curve in log S slightly OVERestimates k
(synthetic check with L = a + B n^-1/2 and true k = 3 gives 3.2).

  python ts_kfactor.py collect <dir with words_*.npz + res_*.json> <ts_prep.npz> <out.json>
  python ts_kfactor.py analyze <collected.json> [figure.png]
Every variant other than "plain" is compared with "plain" (word level: oracle, spec; BPE bridge: in, aux, both).
"""
import glob
import json
import os
import sys

import numpy as np

SS = (1, 4, 16)
EDGES = 2.0 ** np.arange(1, 18)  # bins in e = expected count per 1M tokens: [2,4), [4,8), ...


def collect(rdir, prep, out):
    D = np.load(prep)
    e = D["cnt_full"] * 1e6 / float(D["n_full"])
    b = np.searchsorted(EDGES, e, side="right") - 1
    b[:2] = -1                                         # <unk>, <eos> are excluded
    nb = len(EDGES) - 1
    bins = dict(edges=EDGES.tolist(), words=[int((b == j).sum()) for j in range(nb)],
                e_mean=[float(e[b == j].mean()) if (b == j).any() else None for j in range(nb)],
                train_count={f"S{S}": [float(D[f"cnt_S{S}"][b == j].mean()) if (b == j).any() else None
                                       for j in range(nb)] for S in SS})
    runs = []
    for f in sorted(glob.glob(f"{rdir}/words_*.npz")):
        name = os.path.basename(f)[6:-4]
        r = json.load(open(f"{rdir}/res_{name}.json"))
        W = np.load(f)
        row = dict(v=r["variant"], d=r["d"], S=r["S"], seed=r["seed"], params=r["params"], steps=r["steps"],
                   best_step=r["best_step"], test_nll=r["test_nll"])
        for side in ("in", "out"):
            m = b >= 0
            row[side] = [[float(np.bincount(b[m], weights=W[f"{side}_{k}"][m], minlength=nb)[j])
                          for k in ("n", "nll", "nll2", "cm")] for j in range(nb)]
        runs.append(row)
    json.dump(dict(bins=bins, runs=runs), open(out, "w"))
    print(len(runs), "runs ->", out)


def curves(R, side, v, d, seed=None):
    """mean NLL per bin (rows: S in SS) for one variant/width, pooled over seeds (or one seed)."""
    nb = len(R["bins"]["words"])
    L = np.full((len(SS), nb), np.nan)
    tok = np.zeros((len(SS), nb))
    for i, S in enumerate(SS):
        rs = [r for r in R["runs"] if r["v"] == v and r["d"] == d and r["S"] == S and (seed is None or r["seed"] == seed)]
        if not rs:
            continue
        a = np.array([r[side] for r in rs])            # (seeds, nb, 4)
        n, s = a[..., 0].sum(0), a[..., 1].sum(0)
        L[i] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        tok[i] = n / len(rs)
    return L, tok


def k_factor(Lp, Lo_S, iS):
    """S*/S with Lp(S*) = Lo_S, Lp piecewise linear in log S. Returns (k, extrapolated?)."""
    x = np.log(np.array(SS, float))
    y = Lp
    if not np.all(np.isfinite(y)) or not np.isfinite(Lo_S):
        return np.nan, False
    xS = x[iS]
    if Lo_S >= y[iS]:                                  # oracle no better than plain at the same S
        # interpolate backwards (k < 1) if possible
        for j in range(iS, 0, -1):
            if y[j - 1] >= Lo_S >= y[j]:
                t = (Lo_S - y[j]) / (y[j - 1] - y[j]) if y[j - 1] != y[j] else 0
                return float(np.exp(x[j] - t * (x[j] - x[j - 1]) - xS)), False
        return np.nan, False
    for j in range(iS, len(SS) - 1):                   # forward: find the segment where plain reaches Lo_S
        if y[j] >= Lo_S >= y[j + 1]:
            t = (y[j] - Lo_S) / (y[j] - y[j + 1])
            return float(np.exp(x[j] + t * (x[j + 1] - x[j]) - xS)), False
    sl = (y[-1] - y[-2]) / (x[-1] - x[-2])             # extrapolate the last segment
    if sl >= 0:
        return np.inf, True
    return float(np.exp(x[-1] + (Lo_S - y[-1]) / sl - xS)), True


def analyze(path, fig=None):
    R = json.load(open(path))
    B = R["bins"]
    nb = len(B["words"])
    have = lambda v, d: all(any(r["v"] == v and r["d"] == d and r["S"] == S for r in R["runs"]) for S in SS)
    order = ["oracle", "spec", "in", "aux", "both"]
    variants = sorted({r["v"] for r in R["runs"]} - {"plain"}, key=lambda v: (order + [v]).index(v))
    ds = sorted(d for d in {r["d"] for r in R["runs"]}   # widths with plain and the first variant at every S
                if have("plain", d) and have(variants[0], d))
    seeds = sorted({r["seed"] for r in R["runs"]})
    lab = [f"{int(B['edges'][j])}-{int(B['edges'][j + 1])}" for j in range(nb)]
    print("bins: e = expected count per 1M training tokens (from the full corpus); words per bin:")
    print("  " + "  ".join(f"{l}:{w}" for l, w in zip(lab, B["words"]) if w))
    MINTOK = 2000
    res = {}
    for side in ("out", "in"):
        print(f"\n===== by {'TARGET' if side == 'out' else 'INPUT'} word: data multiplier k, L_plain(k S) = L_v(S)")
        for v in variants:
            for iS, S in enumerate(SS[:2]):
                print(f"-- {v} at S={S}M   (>N* = plain never reaches the prior within the measured range)")
                print("d     " + "".join(f"{l:>12s}" for l, w in zip(lab, B["words"]) if w))
                for d in ds:
                    if not have(v, d):
                        continue
                    Lp, tok = curves(R, side, "plain", d)
                    Lv, _ = curves(R, side, v, d)
                    ks = []
                    for j in range(nb):
                        if not B["words"][j]:
                            continue
                        if tok[iS, j] < MINTOK:
                            ks.append("        -  ")
                            continue
                        k, ex = k_factor(Lp[:, j], Lv[iS, j], iS)
                        # seed spread: k from seed-matched pairs
                        kk = []
                        for s in seeds:
                            a, _ = curves(R, side, "plain", d, s)
                            o, _ = curves(R, side, v, d, s)
                            kk.append(k_factor(a[:, j], o[iS, j], iS)[0])
                        kk = np.array(kk, float)
                        sd = np.nanstd(np.log(kk[np.isfinite(kk) & (kk > 0)])) if np.isfinite(kk).sum() > 1 else np.nan
                        res[(side, v, S, d, j)] = (k, ex, sd)
                        if ex:  # beyond the measured range: only a lower bound is meaningful
                            ks.append(f"   >{SS[-1] // S:<2d}*    ")
                        else:
                            ks.append(f"{k:7.2f} " + (f"±{sd:.1f}" if np.isfinite(sd) else "   ")
                                      if np.isfinite(k) else "      nan  ")
                    print(f"{d:<6d}" + "".join(f"{s:>12s}" for s in ks))
    if fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(1, 1 + len(variants), figsize=(6 * (1 + len(variants)), 5.2))
        cm = plt.get_cmap("viridis")
        e = np.array([x if x else np.nan for x in B["e_mean"]])
        for i, d in enumerate(ds):
            Lp, tok = curves(R, "out", "plain", d)
            Lo, _ = curves(R, "out", variants[0], d)
            c = cm(i / max(1, len(ds) - 1))
            for j in range(nb):
                if B["words"][j] and tok[0, j] >= MINTOK and j % 2 == 0 and d in (ds[0], ds[-1]):
                    n = e[j] * np.array(SS)
                    ax[0].plot(n, Lp[:, j], "-o", color=c, ms=3, lw=1)
                    ax[0].plot(n, Lo[:, j], "--s", color=c, ms=3, lw=1)
            for S, ls in ((1, "-o"), (4, "--s")):
                iS = SS.index(S)
                for iv, v in enumerate(variants):
                    xs, ys = [], []
                    for j in range(nb):
                        if ("out", v, S, d, j) in res:
                            k, ex, _ = res[("out", v, S, d, j)]
                            if np.isfinite(k) and not ex:
                                xs.append(e[j] * S)
                                ys.append(k)
                    ax[1 + iv].plot(xs, ys, ls, color=c, label=f"d={d}, {v}@{S}M" if S == 1 else None, ms=4)
        ax[0].set(xscale="log", xlabel="expected training count n of the target word",
                  ylabel="test NLL on those words (nats)",
                  title=f"(a) per-word learning curves, d={ds[0]} and d={ds[-1]}\n(solid plain, dashed {variants[0]})")
        for iv, v in enumerate(variants):
            a, t = ax[1 + iv], f"({chr(98 + iv)}) data multiplier of '{v}'"
            a.axhline(1, color="gray", lw=0.7)
            a.set(xscale="log", yscale="log", xlabel="training count n of the target word at S",
                  ylabel="k:  L_plain(k n) = L_prior(n)", title=t + "\n(circles S=1M, squares S=4M; interpolated only)")
            a.legend(fontsize=7)
        f.tight_layout()
        f.savefig(fig, dpi=130)
        print("wrote", fig)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(*sys.argv[2:5])
    else:
        analyze(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
