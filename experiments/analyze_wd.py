"""Weight-decay test: does pressure toward low-norm solutions push structured worlds toward K/2?

Reads results/sweep.jsonl (wd = 0) and results/sweep_wd.jsonl (wd > 0).
For each (world, R, wd): P95 = params for 95% recall (best over seeds, log-interpolated),
and the share of the possible structural gain captured relative to the random control
at the same R and weight decay.
"""
import json
import math
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [dict(json.loads(l), wd=0.0) for l in open("results/sweep.jsonl")]
rows += [json.loads(l) for l in open("results/sweep_wd.jsonl")]

best = {}
for r in rows:
    k = (r["world"], r["R"], r["wd"], r["d"])
    if k not in best or (r["acc"], r["info_bits"]) > (best[k]["acc"], best[k]["info_bits"]):
        best[k] = r
groups = defaultdict(list)
for (w, R, wd, d), r in best.items():
    groups[(w, R, wd)].append(r)


def p_at(rs, target=0.95):
    rs = sorted(rs, key=lambda r: r["params"])
    for a, b in zip(rs, rs[1:]):
        if a["acc"] < target <= b["acc"]:
            t = (target - a["acc"]) / (b["acc"] - a["acc"])
            return math.exp(math.log(a["params"]) + t * (math.log(b["params"]) - math.log(a["params"])))
    return None


WDS = sorted({k[2] for k in groups})
STRUCT = [("matching", 1), ("village", 2), ("village", 4)]
res = {}
print(f"{'world':12s} {'wd':>4s} {'K/2':>6s} {'P95':>6s} {'P95 rand':>8s} {'P95/(K/2)':>9s} {'gain captured':>13s}")
for w, R in STRUCT:
    for wd in WDS:
        if (w, R, wd) not in groups or ("random", R, wd) not in groups:
            continue
        K = groups[(w, R, wd)][0]["K_bits"]
        Kr = groups[("random", R, wd)][0]["K_bits"]
        ps, pr = p_at(groups[(w, R, wd)]), p_at(groups[("random", R, wd)])
        if ps is None or pr is None:
            print(f"{w} R={R} wd={wd}: threshold not bracketed by the d grid"); continue
        overhead = pr / (Kr / 2)                    # random-world overhead at this wd
        ideal = overhead * K / 2                    # structured world, if structure were fully used
        gain = (pr - ps) / (pr - ideal)
        res[(w, R, wd)] = dict(K2=K / 2, P=ps, Prand=pr, ideal=ideal, gain=gain)
        print(f"{w + ' R=' + str(R):12s} {wd:4.1f} {K/2:6.0f} {ps:6.0f} {pr:8.0f} {ps/(K/2):9.2f} {gain:12.0%}")

# plot: one row per structured world, P95 for each wd, plus random control and ideal
COL = {0.0: "#257de0", 0.1: "#f47230", 1.0: "#00b894"}
TEXT, MUTED = "#191919", "#666666"
fig, ax = plt.subplots(figsize=(9, 3.8))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
ax.tick_params(colors=MUTED); ax.grid(True, axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
for i, (w, R) in enumerate(STRUCT):
    y0 = len(STRUCT) - 1 - i
    for j, wd in enumerate(WDS):
        if (w, R, wd) not in res:
            continue
        r = res[(w, R, wd)]; y = y0 + 0.22 * (1 - j)
        ax.plot([r["ideal"], r["Prand"]], [y, y], color="#d0d0d0", lw=2, zorder=1)
        ax.scatter([r["ideal"], r["Prand"]], [y, y], marker="|", s=120, color=MUTED, zorder=2)
        ax.scatter(r["P"], y, s=70, color=COL[wd], edgecolor="white", lw=2, zorder=3,
                   label=f"weight decay {wd:g}" if i == 0 else None)
        ax.text(r["Prand"] * 1.03, y, f"{r['gain']:.0%}", va="center", fontsize=8.5, color=TEXT)
ax.set_yticks(range(len(STRUCT)))
ax.set_yticklabels([f"{w} R={R}" for w, R in reversed(STRUCT)], color=TEXT)
ax.set_xscale("log"); ax.set_xlabel("parameters for 95% recall", color=TEXT)
ax.set_title("Weight decay vs. structure use   (|  left: ideal K/2 · overhead,  |  right: random control;  % = gain captured)",
             color=TEXT, fontsize=9.5, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, labelcolor=TEXT)
fig.tight_layout()
fig.savefig("results/weight_decay.png", dpi=150)
print("saved results/weight_decay.png")
