"""Analyse the TinyStories latent-prior sweep.  python ts_analyze.py <results.json> <out.png>

results.json: list of res_*.json dicts (as written by ts_train.py, see ts_compact.py).
Key quantity: the test loss gap  plain - oracle  (and plain - spec) on the token after a word w,
bucketed by how often w occurred in the model's training subset (the analogue of facts per entity).
"""
import collections
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open(sys.argv[1]))
if isinstance(R, dict):  # compact format (ts_results_tiny.json): bucket counts stored once per subset
    cols = R["cols"].split(",")[:10]
    R = [dict(zip(cols, x[:10]), buckets=R["buckets"],
              by_input=[[n, s, 0.0, c] for n, (s, c) in zip(R["n"][f"by_input_S{x[2]}"], x[10])],
              by_target=[[n, s, 0.0, c] for n, (s, c) in zip(R["n"][f"by_target_S{x[2]}"], x[11])])
         for x in R["runs"]]
BK = R[0]["buckets"]
G = collections.defaultdict(list)
for r in R:
    G[(r["variant"], r["d"], r["S"])].append(r)
# widths with plain and oracle runs at every subset size (a stopped sweep can leave a width incomplete)
DS = sorted(d for d in {r["d"] for r in R} if all(G[(v, d, S)] for v in ("plain", "oracle") for S in sorted({r["S"] for r in R})))
SS = sorted({r["S"] for r in R})
VARS = [v for v in ("plain", "spec", "oracle") if any(k[0] == v for k in G)]
COL = {"plain": "#222222", "spec": "#2a7fde", "oracle": "#ee6a2f"}


def ms(xs):
    xs = np.array(xs, float)
    return xs.mean(), (xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else np.nan), len(xs)


def bucket(r, by, j, q="nll"):
    n, s, s2, cm = r[by][j]
    return np.nan if n == 0 else (s / n if q == "nll" else cm / n)


def merged(r, by, js, q="nll"):
    n = sum(r[by][j][0] for j in js)
    k = 1 if q == "nll" else 3
    return sum(r[by][j][k] for j in js) / n if n else np.nan


def gap(by, js, d, S, ref="oracle", q="nll"):
    """per-seed paired gap plain - ref (seeds share the data order), mean and se"""
    a = {r["seed"]: merged(r, by, js, q) for r in G[("plain", d, S)]}
    b = {r["seed"]: merged(r, by, js, q) for r in G[(ref, d, S)]}
    xs = [a[s] - b[s] for s in a if s in b]
    return ms(xs) if xs else (np.nan, np.nan, 0)


def fmt(m, s, n):
    return "      -      " if not n else (f"{m:6.3f}±{s:.3f}({n})" if n > 1 else f"{m:6.3f}      ({n})")


print("== overall test loss (nats/token) and params")
for S in SS:
    print(f"-- S = {S}M train tokens")
    for v in VARS:
        row = [fmt(*ms([r["test_nll"] for r in G[(v, d, S)]])) if G[(v, d, S)] else fmt(0, 0, 0) for d in DS]
        print(f"{v:7s}", "  ".join(row))
print("params (plain):", {d: G[("plain", d, SS[0])][0]["params"] for d in DS if G[("plain", d, SS[0])]})
print("best step (plain):", {(d, S): [r["best_step"] for r in G[("plain", d, S)]] for S in SS for d in DS})

print("\n== test tokens per input-count bucket:", {S: [G[("plain", DS[0], S)][0]["by_input"][j][0]
                                                     for j in range(len(BK))] for S in SS if G[("plain", DS[0], S)]})
for by in ("by_input", "by_target"):
    for ref in ("oracle", "spec"):
        print(f"\n== loss gap plain - {ref} (nats), {by.replace('_', ' ')} word's train count; rows d, cols buckets")
        for S in SS:
            print(f"-- S = {S}M   " + "".join(f"{b:>16s}" for b in BK))
            for d in DS:
                print(f"d={d:4d}       " + "".join(fmt(*gap(by, [j], d, S, ref))[:16].rjust(16) for j in range(len(BK))))

print("\n== oracle-class mass on the next word (analogue of village mass), by TARGET train count")
for S in SS:
    print(f"-- S = {S}M   " + "".join(f"{b:>9s}" for b in BK))
    for v in VARS:
        for d in DS:
            if G[(v, d, S)]:
                print(f"{v:6s} d={d:4d} " + "".join(f"{np.nanmean([bucket(r, 'by_target', j, 'cm') for r in G[(v, d, S)]]):9.3f}"
                                                   for j in range(len(BK))))

RARE = [1, 2, 3]  # input word seen 1..9 times in training
print("\n== rare input words (train count 1-9): gap plain - oracle vs d; power-law exponent of gap ~ d^-a")
for S in SS:
    g = [gap("by_input", RARE, d, S) for d in DS]
    ok = [(d, m) for d, (m, s, n) in zip(DS, g) if n and m > 0]
    a = -np.polyfit(np.log([x[0] for x in ok]), np.log([x[1] for x in ok]), 1)[0] if len(ok) > 2 else np.nan
    print(f"S={S:3d}M  " + "  ".join(f"d={d}:{m:+.3f}" for d, (m, s, n) in zip(DS, g)) + f"   a={a:.2f}")
MID = [None, 1.0, 2.45, 6.0, 17.6, 56.0, 316.0, None]  # geometric bucket midpoints (0 and 1000+ excluded)
MIN_TOK = 1000


def collapse(d, S, by="by_input", ref="oracle"):
    """(n, gap, se) for buckets with >= MIN_TOK test tokens"""
    r0 = G[("plain", d, S)][0]
    out = []
    for j in range(len(BK)):
        if MID[j] and r0[by][j][0] >= MIN_TOK:
            m, s, _ = gap(by, [j], d, S, ref)
            out.append((MID[j], m, s))
    return out


print("\n== gap(n) collapse: fit gap ~ n^-b over buckets with >= 1000 test tokens (counts 1..999)")
for by in ("by_input", "by_target"):
    for d in DS:
        pts = [x for S in SS for x in collapse(d, S, by) if x[1] > 0]
        if len(pts) > 2:
            b = -np.polyfit(np.log([x[0] for x in pts]), np.log([x[1] for x in pts]), 1)[0]
            print(f"{by:9s} d={d:4d}: b = {b:.2f}  ({len(pts)} points, all S)")
print("\n== frequent input words (count >= 100): gap plain - oracle")
for S in SS:
    print(f"S={S:3d}M  " + "  ".join(f"d={d}:{gap('by_input', [6, 7], d, S)[0]:+.3f}" for d in DS))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 3, figsize=(19, 11))
a = ax[0, 0]
for v in VARS:
    for S, ls in zip(SS, ("-", "--", ":")):
        pts = [(G[(v, d, S)][0]["params"], *ms([r["test_nll"] for r in G[(v, d, S)]])[:2]) for d in DS if G[(v, d, S)]]
        if pts:
            p, m, s = map(np.array, zip(*pts))
            a.errorbar(p, m, yerr=np.nan_to_num(s), color=COL[v], ls=ls, marker="o", ms=4, capsize=2,
                       label=f"{v}, S={S}M")
a.set_xscale("log"); a.set_xlabel("parameters"); a.set_ylabel("test loss (nats/token)")
a.set_title("(a) overall test loss"); a.legend(fontsize=7, ncol=3)
for i, S in enumerate(SS[:1]):
    a = ax[0, 1 + i]
    cm = plt.cm.viridis(np.linspace(0, 0.9, len(DS)))
    for d, c in zip(DS, cm):
        g = [gap("by_input", [j], d, S) for j in range(len(BK))]
        a.errorbar(range(len(BK)), [x[0] for x in g], yerr=np.nan_to_num([x[1] for x in g]), color=c, marker="o",
                   ms=4, capsize=2, label=f"d={d}")
    a.axhline(0, color="grey", lw=0.8)
    a.set_xticks(range(len(BK))); a.set_xticklabels(BK)
    a.set_xlabel("train count of the input word w"); a.set_ylabel("loss(plain) - loss(oracle), nats")
    a.set_title(f"({'bc'[i]}) gain from the class prior by word frequency, S={S}M"); a.legend(fontsize=8)
a = ax[0, 2]
for S, mk in zip(SS, ("o", "s", "^")):
    for d, c in zip(DS, plt.cm.viridis(np.linspace(0, 0.9, len(DS)))):
        pts = [x for x in collapse(d, S) if x[1] > 0]
        if pts and d >= 32:
            n, m, s_ = map(np.array, zip(*pts))
            a.errorbar(n, m, yerr=np.nan_to_num(s_), color=c, marker=mk, ls="-", ms=5, capsize=2,
                       label=f"d={d}, S={S}M")
nn = np.array([1.0, 400.0])
a.plot(nn, 0.3 * nn ** -0.5, "k--", lw=1, label="n^-1/2")
a.plot(nn, 0.3 * nn ** -1.0, "k:", lw=1, label="n^-1")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("train count n of the input word (bucket midpoint)")
a.set_ylabel("loss(plain) - loss(oracle), nats"); a.legend(fontsize=6, ncol=3)
a.set_title("(c) gap vs facts per word, all subsets (>=1000 test tokens per point)")
a = ax[1, 0]
for S, ls in zip(SS, ("-", "--", ":")):
    g = [gap("by_input", RARE, d, S) for d in DS]
    a.errorbar(DS, [x[0] for x in g], yerr=np.nan_to_num([x[1] for x in g]), color="#ee6a2f", ls=ls, marker="o",
               capsize=2, label=f"oracle, S={S}M")
    g = [gap("by_input", RARE, d, S, ref="spec") for d in DS]
    a.errorbar(DS, [x[0] for x in g], yerr=np.nan_to_num([x[1] for x in g]), color="#2a7fde", ls=ls, marker="s",
               capsize=2, label=f"spec, S={S}M")
a.axhline(0, color="grey", lw=0.8)
a.set_xscale("log", base=2); a.set_xlabel("width d"); a.set_ylabel("gain on rare input words (count 1-9), nats")
a.set_title("(d) does width close the gap? (rare words)"); a.legend(fontsize=7, ncol=2)
a = ax[1, 1]
for (js, lab), c in zip((([3], "4-9"), ([4], "10-31"), ([5], "32-99"), ([6, 7], "100+")),
                        ("#d62728", "#ee6a2f", "#2a7fde", "#222222")):
    for S, ls in zip(SS, ("-", "--", ":")):
        if G[("plain", DS[0], S)][0]["by_input"][js[0]][0] < MIN_TOK:
            continue
        g = [gap("by_input", js, d, S) for d in DS]
        a.errorbar(DS, [x[0] for x in g], yerr=np.nan_to_num([x[1] for x in g]), color=c, ls=ls, marker="o",
                   ms=4, capsize=2, label=f"count {lab}, S={S}M")
a.axhline(0, color="grey", lw=0.8)
a.set_xscale("log", base=2); a.set_xlabel("width d"); a.set_ylabel("loss(plain) - loss(oracle), nats")
a.set_title("(e) gap vs width by word frequency (populated buckets)"); a.legend(fontsize=6, ncol=2)
a = ax[1, 2]
S = SS[0]
for v in VARS:
    for js, ls, lab in (([1, 2, 3], "-", "rare target (1-9)"), ([6, 7], ":", "frequent target (100+)")):
        y = [np.mean([merged(r, "by_target", js, "cm") for r in G[(v, d, S)]]) if G[(v, d, S)] else np.nan for d in DS]
        a.plot(DS, y, color=COL[v], ls=ls, marker="o", label=f"{v}, {lab}")
a.set_xscale("log", base=2); a.set_xlabel("width d"); a.set_ylabel("mass on the next word's oracle class")
a.set_title(f"(f) class mass (village-mass analogue), S={S}M"); a.legend(fontsize=7)
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=110)
print("wrote", sys.argv[2])
