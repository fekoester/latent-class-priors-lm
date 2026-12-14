"""Analyse heldout.py results.

  python heldout_analyze.py reduce <out.json> <file.jsonl> ...   -> small summary (run where the jsonl files are)
  python heldout_analyze.py plot <summary.json> <out.png>        -> tables + figure
"""
import json
import sys
from collections import defaultdict

import numpy as np

VARIANTS = ["base", "base_wd", "spec", "bethe", "oracle"]
BINS = [(4, 5), (6, 9), (10, 19), (20, 39), (40, 79), (80, 1000)]
BAYES_MASS = 0.8


def reduce(out, files):
    runs = defaultdict(list)
    for fn in files:
        for line in open(fn):
            r = json.loads(line)
            bins = []
            for lo, hi in BINS:
                vs = [v for v in r["villages"] if lo <= v["size"] <= hi]
                bins.append(dict(n=sum(v["n_test"] for v in vs),
                                 mass_end=sum(v["mass_end"] for v in vs), hit_end=sum(v["hit_end"] for v in vs),
                                 chance=sum(v["n_test"] * v["size"] / 512 for v in vs)))
            end = r["curve"][-1]
            runs[f'{r["variant"]}|{r["d"]}'].append(dict(
                seed=r["seed"], params=r["params"], k=r["k"], nmi=r["nmi"], chance=r["chance_mass"],
                bayes_nll=r["bayes_nll"], train_acc=end["train_acc"], mass_end=end["mass"], hit_end=end["hit"],
                nll_end=end["nll"], mass_best=max(c["mass"] for c in r["curve"]),
                curve=[(c["step"], round(c["mass"], 4), round(c["train_acc"], 4)) for c in r["curve"]], bins=bins))
    json.dump(runs, open(out, "w"))
    print(out, {k: len(v) for k, v in runs.items()})


def plot(summary, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = json.load(open(summary))
    ds = sorted({int(k.split("|")[1]) for k in S})
    m = lambda rs, q: np.mean([r[q] for r in rs])
    se = lambda rs, q: np.std([r[q] for r in rs]) / np.sqrt(len(rs))

    print(f"{'variant':8s} {'d':>3s} {'n':>3s} {'params':>7s} {'k':>5s} {'NMI':>5s} {'train':>6s} "
          f"{'mass_end':>9s} {'mass_best':>9s} {'hit':>6s} {'nll':>6s}  (chance mass {m(S[next(iter(S))], 'chance'):.3f}, "
          f"Bayes 0.8, Bayes nll {m(S[next(iter(S))], 'bayes_nll'):.2f}, chance nll {np.log(512):.2f})")
    for v in VARIANTS:
        for d in ds:
            rs = S.get(f"{v}|{d}")
            if not rs:
                continue
            nmi = "" if rs[0]["nmi"] is None else f"{m(rs, 'nmi'):.3f}"
            print(f"{v:8s} {d:3d} {len(rs):3d} {m(rs, 'params'):7.0f} {m(rs, 'k'):5.1f} {nmi:>5s} {m(rs, 'train_acc'):6.3f} "
                  f"{m(rs, 'mass_end'):6.3f}±{se(rs, 'mass_end'):.3f} {m(rs, 'mass_best'):9.3f} {m(rs, 'hit_end'):6.3f} {m(rs, 'nll_end'):6.2f}")

    def binned(v, d, q="mass_end"):
        rs = S[f"{v}|{d}"]
        n = np.array([[b["n"] for b in r["bins"]] for r in rs]).sum(0)
        x = np.array([[b[q] for b in r["bins"]] for r in rs]).sum(0)
        c = np.array([[b["chance"] for b in r["bins"]] for r in rs]).sum(0)
        return x / np.maximum(n, 1), c / np.maximum(n, 1), n

    for d in ds:
        print(f"\nmass on own village by village size, d={d} (end of training)")
        cols = {v: binned(v, d) for v in VARIANTS if f"{v}|{d}" in S}
        print(f"{'size':>9s} {'n_test':>7s} {'chance':>7s} " + " ".join(f"{v:>8s}" for v in cols))
        any_v = next(iter(cols.values()))
        for i, (lo, hi) in enumerate(BINS):
            print(f"{lo:>4d}-{hi:<4d} {any_v[2][i]:7d} {any_v[1][i]:7.3f} " +
                  " ".join(f"{cols[v][0][i]:8.3f}" for v in VARIANTS if v in cols))

    colors = {"base": "#666666", "base_wd": "#f2a600", "spec": "#257de0", "bethe": "#00b894", "oracle": "#f47230"}
    labels = {"base": "plain", "base_wd": "plain + wd 0.1", "spec": "spectral codes (k=32)",
              "bethe": "Bethe-Hessian codes (k est.)", "oracle": "oracle codes"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    chance = m(S[next(iter(S))], "chance")
    for v in VARIANTS:
        xs = [d for d in ds if f"{v}|{d}" in S]
        if not xs:
            continue
        y = [m(S[f"{v}|{d}"], "mass_end") for d in xs]
        e = [se(S[f"{v}|{d}"], "mass_end") for d in xs]
        ax[0].errorbar(xs, y, yerr=e, marker="o", color=colors[v], label=labels[v], capsize=3)
    ax[0].axhline(BAYES_MASS, color="#191919", ls="--", lw=1); ax[0].text(ds[0], BAYES_MASS + 0.01, "Bayes (knows villages)", fontsize=8)
    ax[0].axhline(chance, color="#191919", ls=":", lw=1); ax[0].text(ds[0], chance + 0.01, "chance", fontsize=8)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(ds); ax[0].set_xticklabels(ds)
    ax[0].set_xlabel("width d"); ax[0].set_ylabel("prob. mass on own village (held-out facts)")
    ax[0].set_title("Generalisation to unseen facts (end of training)")
    ax[0].set_ylim(0, 0.85)

    dmid = 16 if 16 in ds else ds[len(ds) // 2]
    for v in VARIANTS:
        if f"{v}|{dmid}" not in S:
            continue
        rs = S[f"{v}|{dmid}"]
        steps = [c[0] for c in rs[0]["curve"]]
        mass = np.mean([[c[1] for c in r["curve"]] for r in rs], 0)
        acc = np.mean([[c[2] for c in r["curve"]] for r in rs], 0)
        ax[1].plot(steps, mass, color=colors[v], label=labels[v])
        ax[1].plot(steps, acc, color=colors[v], ls=":", lw=1)
    ax[1].axhline(chance, color="#191919", ls=":", lw=1)
    ax[1].set_xlabel("step"); ax[1].set_ylabel("held-out village mass (solid), train recall (dotted)")
    ax[1].set_title(f"Training dynamics, d={dmid}")
    ax[1].set_ylim(0, 1.02)

    x = np.arange(len(BINS))
    w = 0.16
    for i, v in enumerate(VARIANTS):
        if f"{v}|{dmid}" not in S:
            continue
        y, c, n = binned(v, dmid)
        ax[2].bar(x + (i - 2) * w, y, w, color=colors[v], label=labels[v])
    ax[2].plot(x, c, "k_", ms=22, mew=2, label="chance")
    ax[2].axhline(BAYES_MASS, color="#191919", ls="--", lw=1)
    ax[2].set_xticks(x); ax[2].set_xticklabels([f"{lo}-{hi}" if hi < 1000 else f"{lo}+" for lo, hi in BINS])
    ax[2].set_xlabel("village size"); ax[2].set_ylabel("prob. mass on own village")
    ax[2].set_title(f"By village size, d={dmid}")
    ax[2].set_ylim(0, 0.85)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(png, dpi=150)
    print("wrote", png)


if __name__ == "__main__":
    if sys.argv[1] == "reduce":
        reduce(sys.argv[2], sys.argv[3:])
    else:
        plot(sys.argv[2], sys.argv[3])
