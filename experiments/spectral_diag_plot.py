"""Figure for the spectral diagnosis: per-village recovery vs village size for several clusterings."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import spectral_diag as sd
import toyworld as tw
import zipfworld as zw

BINS = [(4, 5), (6, 9), (10, 19), (20, 39), (40, 79), (80, 1000)]
METHODS = [("normadj", "normalised adjacency, k=32 (used so far)", "#257de0"),
           ("bethe", "Bethe Hessian, k estimated", "#00b894"),
           ("bethe_rec", "recursive Bethe Hessian", "#f47230")]
nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
res = {}
for m, _, _ in METHODS:
    rows = []
    for s in range(nseeds):
        X, R, Y, noise, vo = zw.make_zipf_world(np.random.default_rng(5000 + s))
        pred, k = sd.cluster(sd.adjacency(X, Y), m, zw.C, np.random.default_rng(s))
        rows += sd.per_village(vo, pred)
    res[m] = {q: [np.mean([r[q] for r in rows if lo <= r["size"] <= hi]) for lo, hi in BINS]
              for q in ("jac", "compl", "purity", "n_clusters")}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
x = np.arange(len(BINS))
for m, lab, c in METHODS:
    ax[0].plot(x, res[m]["jac"], "o-", color=c, label=lab)
    ax[1].plot(x, res[m]["compl"], "o-", color=c)
    ax[1].plot(x, res[m]["purity"], "s--", color=c, mfc="white")
    ax[2].plot(x, res[m]["n_clusters"], "o-", color=c)
ax[0].axhline(0.075, color="#666666", ls=":", lw=1); ax[0].text(4.3, 0.035, "chance", fontsize=8, color="#666666")
ax[0].set_ylabel("best-match Jaccard"); ax[0].set_title("Village recovery")
ax[1].set_ylabel("completeness (solid)  /  purity (dashed)"); ax[1].set_title("Over-splitting vs lumping")
ax[2].set_ylabel("# clusters a village is spread over"); ax[2].set_title("Fragmentation")
for a in ax:
    a.set_xticks(x); a.set_xticklabels([f"{lo}-{hi}" if hi < 1000 else f"{lo}+" for lo, hi in BINS])
    a.set_xlabel("village size (members)")
ax[0].set_ylim(0, 1); ax[1].set_ylim(0, 1)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("results/spectral_diag.png", dpi=150)
for m, _, _ in METHODS:
    print(m, {q: np.round(v, 3).tolist() for q, v in res[m].items()})
