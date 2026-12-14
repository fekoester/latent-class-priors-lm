"""Codebook latent-slot test: does an explicit discrete-latent slot let the model use the shared villages?

Reads results/sweep.jsonl (variant base, wd 0) and results/sweep_cb.jsonl (variants cb, cb_ent).
Reports P95 (params for 95% recall), gain captured vs. the random control of the same variant,
and village recovery (NMI of code assignments vs. true villages) for near-threshold village runs.
"""
import json
import math
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [dict(json.loads(l), variant="base") for l in open("results/sweep.jsonl")]
rows += [json.loads(l) for l in open("results/sweep_cb.jsonl")]
import os
if os.path.exists("results/sweep_fixed.jsonl"):
    rows += [json.loads(l) for l in open("results/sweep_fixed.jsonl")]
LABEL_COST = 512 * 4 / 2  # 512 fixed 4-bit labels, in param-equivalents at 2 bits/param

best = {}
for r in rows:
    k = (r["world"], r["R"], r["variant"], r["d"])
    if k not in best or (r["acc"], r["info_bits"]) > (best[k]["acc"], best[k]["info_bits"]):
        best[k] = r
groups = defaultdict(list)
for (w, R, v, d), r in best.items():
    groups[(w, R, v)].append(r)


def p_at(rs, target=0.95):
    rs = sorted(rs, key=lambda r: r["params"])
    for a, b in zip(rs, rs[1:]):
        if a["acc"] < target <= b["acc"]:
            t = (target - a["acc"]) / (b["acc"] - a["acc"])
            return math.exp(math.log(a["params"]) + t * (math.log(b["params"]) - math.log(a["params"])))
    return None


VARS = [v for v in ["base", "cb", "cb_ent", "spectral", "oracle"] if any(r["variant"] == v for r in rows)]
LABEL = {"base": "plain", "cb": "+ learned codebook", "cb_ent": "+ codebook, one-hot pressure",
         "spectral": "+ spectral-clustering codes", "oracle": "+ true-village codes (oracle)"}
res = {}
print(f"{'world':10s} {'variant':8s} {'K/2':>6s} {'P95 raw':>7s} {'P95':>7s} {'P95 rand':>8s} {'P95/(K/2)':>9s} {'gain':>6s} {'NMI':>5s}")
for R in (2, 4):
    for v in VARS:
        gv, gr = groups.get(("village", R, v)), groups.get(("random", R, v))
        if not gv or not gr:
            continue
        K, Kr = gv[0]["K_bits"], gr[0]["K_bits"]
        ps, pr = p_at(gv), p_at(gr)
        if ps is None or pr is None:
            print(f"village R={R} {v}: threshold not bracketed"); continue
        ideal = pr / (Kr / 2) * K / 2
        raw = ps
        if v in ("spectral", "oracle"):
            ps = ps + LABEL_COST  # charge the 512 stored 4-bit village labels
        gain = (pr - ps) / (pr - ideal)
        # village recovery for runs near the threshold (all seeds, 0.5 <= acc <= 1)
        nm = [r["nmi"] for r in rows if r["world"] == "village" and r["R"] == R and r["variant"] == v
              and r.get("nmi") is not None and 0.5 <= r["acc"]]
        nmi = sum(nm) / len(nm) if nm else float("nan")
        res[(R, v)] = dict(K2=K / 2, P=ps, Prand=pr, ideal=ideal, gain=gain, nmi=nmi)
        print(f"village R={R} {v:8s} {K/2:6.0f} {raw:6.0f} {ps:7.0f} {pr:8.0f} {ps/(K/2):9.2f} {gain:6.0%} {nmi:5.2f}")

COL = {"base": "#257de0", "cb": "#f47230", "cb_ent": "#00b894", "spectral": "#f2a600", "oracle": "#ee7fac"}
TEXT, MUTED = "#191919", "#666666"
fig, ax = plt.subplots(figsize=(9.5, 4.6))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
ax.tick_params(colors=MUTED); ax.grid(True, axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
for i, R in enumerate((2, 4)):
    y0 = 1 - i
    for j, v in enumerate(VARS):
        if (R, v) not in res:
            continue
        r = res[(R, v)]; y = y0 + 0.17 * (2 - j)
        ax.plot([r["ideal"], r["Prand"]], [y, y], color="#d0d0d0", lw=2, zorder=1)
        ax.scatter([r["ideal"], r["Prand"]], [y, y], marker="|", s=120, color=MUTED, zorder=2)
        ax.scatter(r["P"], y, s=70, color=COL[v], edgecolor="white", lw=2, zorder=3,
                   label=LABEL[v] if i == 1 else None)
        nm = "" if math.isnan(r["nmi"]) else f"   NMI {r['nmi']:.2f}"
        ax.text(r["Prand"] * 1.03, y, f"{r['gain']:.0%}{nm}", va="center", fontsize=8.5, color=TEXT)
ax.set_yticks([0, 1]); ax.set_yticklabels(["village R=4", "village R=2"], color=TEXT)
ax.set_xscale("log"); ax.set_xlabel("parameters for 95% recall (fixed-code variants include label cost 512×4 bits)", color=TEXT)
ax.set_title("Explicit latent slot vs. village structure   (|  ideal K/2 · overhead,  |  random control;  % = gain captured)",
             color=TEXT, fontsize=9.5, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, labelcolor=TEXT)
fig.tight_layout()
fig.savefig("results/codebook.png", dpi=150)
print("saved results/codebook.png")
