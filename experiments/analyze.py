"""Summarise sweep.jsonl: capacity (bits/param) and params needed vs true description length K."""
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/sweep.jsonl"
out_png = sys.argv[2] if len(sys.argv) > 2 else "experiments/results/toyworld.png"
rows = [json.loads(l) for l in open(path)]

# best over seeds for each (world, R, d)
best = {}
for r in rows:
    k = (r["world"], r["R"], r["d"])
    if k not in best or (r["acc"], r["info_bits"]) > (best[k]["acc"], best[k]["info_bits"]):
        best[k] = r

groups = defaultdict(list)
for (w, R, d), r in best.items():
    groups[(w, R)].append(r)

COL = {"random": "#257de0", "village": "#f47230", "matching": "#00b894"}
TEXT, MUTED = "#191919", "#666666"

summary = []
print(f"{'world':9s} {'R':>2s} {'facts':>5s} {'K bits':>7s} {'naive bits':>10s} {'P* (99%)':>9s} "
      f"{'K/P*':>6s} {'max bits/param':>14s} {'steps->99%':>10s}")
for (w, R), rs in sorted(groups.items()):
    rs.sort(key=lambda r: r["params"])
    K = rs[0]["K_bits"]
    naive = rs[0]["n_facts"] * 9
    ok = [r for r in rs if r["acc"] >= 0.99]
    Pstar = ok[0]["params"] if ok else None
    steps = ok[-1]["steps_to_99"] if ok else None  # exposures for the largest model
    # capacity: in under-capacity regime, info stored per param (meaningful for random world)
    under = [r for r in rs if r["acc"] < 0.99]
    bpp = max((r["info_bits"] / r["params"] for r in under), default=float("nan"))
    summary.append(dict(world=w, R=R, K=K, naive=naive, Pstar=Pstar, bpp=bpp, steps=steps))
    print(f"{w:9s} {R:2d} {rs[0]['n_facts']:5d} {K:7.0f} {naive:10d} {str(Pstar):>9s} "
          f"{(K / Pstar if Pstar else float('nan')):6.2f} {bpp:14.2f} {str(steps):>10s}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.6))
for ax in (a1, a2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)

# Panel 1: bits stored vs params, random worlds
for (w, R), rs in sorted(groups.items()):
    if w != "random":
        continue
    rs.sort(key=lambda r: r["params"])
    P = [r["params"] for r in rs]; I = [r["info_bits"] for r in rs]
    a1.plot(P, I, "-o", color=COL["random"], lw=2, ms=5, alpha=0.45 + 0.18 * R / 1.5 if R < 4 else 1.0)
    a1.axhline(rs[0]["K_bits"], color=MUTED, lw=1, ls=":")
    a1.text(P[-1] * 1.08, I[-1], f"R={R}  (K={rs[0]['K_bits']:.0f})", color=TEXT, va="center", fontsize=9)
xs = [1e3, 8e4]
a1.plot(xs, [2 * x for x in xs], color=MUTED, lw=1, ls="--")
a1.text(1.4e3, 2 * 1.4e3 * 1.35, "2 bits/param", color=MUTED, fontsize=9, rotation=0)
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlabel("parameters", color=TEXT); a1.set_ylabel("bits stored  Σ(9 − CE)", color=TEXT)
a1.set_title("Random facts: storage saturates at K", color=TEXT, fontsize=11, loc="left")

# Panel 2: per world, params at 95% recall (interpolated in log P) vs. ideal = bits / 2
import math
def p_at(rs, target=0.95):
    rs = sorted(rs, key=lambda r: r["params"])
    for a, b in zip(rs, rs[1:]):
        if a["acc"] < target <= b["acc"]:
            t = (target - a["acc"]) / (b["acc"] - a["acc"])
            return math.exp(math.log(a["params"]) + t * (math.log(b["params"]) - math.log(a["params"])))
    return None
order = [("random", 1), ("matching", 1), ("village", 1), ("random", 2), ("village", 2), ("random", 4), ("village", 4)]
SER = {"naive": ("#257de0", "naive bits / 2  (each fact stored separately)"),
       "ideal": ("#00b894", "true K / 2  (optimal encoding at 2 bits/param)"),
       "meas":  ("#f47230", "measured: params for 95% recall")}
for i, key in enumerate(order):
    rs = groups[key]; y = len(order) - 1 - i
    K, naive = rs[0]["K_bits"], rs[0]["n_facts"] * 9
    pm = p_at(rs)
    a2.plot([min(K / 2, pm), max(naive / 2, pm)], [y, y], color="#d0d0d0", lw=2, zorder=1)
    for k, x in (("naive", naive / 2), ("ideal", K / 2), ("meas", pm)):
        a2.scatter(x, y, s=70, color=SER[k][0], edgecolor="white", lw=2, zorder=3,
                   label=SER[k][1] if i == 0 else None)
    print(f"{key}: naive/2={naive/2:.0f} K/2={K/2:.0f} P95={pm:.0f}  overhead vs ideal={pm/(K/2):.2f}x")
a2.set_yticks(range(len(order)))
a2.set_yticklabels([f"{w} R={R}" for w, R in reversed(order)], color=TEXT)
a2.set_xscale("log"); a2.set_xlabel("parameters", color=TEXT)
a2.grid(True, axis="y", lw=0)
a2.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=1, labelcolor=TEXT)
a2.set_title("Structure is only partly exploited: params stay above true K / 2", color=TEXT, fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(out_png, dpi=150)
json.dump(summary, open(out_png.replace(".png", "_summary.json"), "w"), indent=1)
print("saved", out_png)
