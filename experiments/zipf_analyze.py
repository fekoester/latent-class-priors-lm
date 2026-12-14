"""Zipf world analysis.

Two modes:
  python zipf_analyze.py reduce <out_sums.json> <in1.jsonl> [in2.jsonl ...]
      -> per (variant, d, evidence-bin) sums and counts (small; mergeable across machines)
  python zipf_analyze.py plot <out.png> <sums1.json> [sums2.json ...]
      -> merge sums, print tables, plot

Evidence of a village = number of within-village facts (n_in) in the data.
"""
import json
import sys
from collections import defaultdict

BINS = [1, 4, 8, 16, 32, 64, 128, 10_000]  # n_in bin edges (left-inclusive)
KEYS = ["acc", "acc_in", "jac_spec", "jac_emb"]


def bin_of(n):
    for i in range(len(BINS) - 1):
        if BINS[i] <= n < BINS[i + 1]:
            return i
    return None


def reduce(out, paths):
    S = defaultdict(lambda: defaultdict(float))
    runs = defaultdict(lambda: defaultdict(float))
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            rk = f"{r['variant']}|{r['d']}"
            runs[rk]["n"] += 1; runs[rk]["acc"] += r["acc"]; runs[rk]["params"] += r["params"]
            runs[rk]["nmi_spec"] += r["nmi_spec"]
            for v in r["villages"]:
                b = bin_of(v["n_in"])
                if b is None:
                    continue
                k = f"{r['variant']}|{r['d']}|{b}"
                S[k]["n"] += 1
                S[k]["size"] += v["size"]; S[k]["n_in"] += v["n_in"]
                for q in KEYS:
                    if v.get(q) is not None:
                        S[k][q] += v[q]; S[k][q + "_n"] += 1
    json.dump({"bins": S, "runs": runs}, open(out, "w"))


def merge(paths):
    S = defaultdict(lambda: defaultdict(float)); R = defaultdict(lambda: defaultdict(float))
    for p in paths:
        j = json.load(open(p))
        for dst, src in ((S, j["bins"]), (R, j["runs"])):
            for k, d in src.items():
                for q, x in d.items():
                    dst[k][q] += x
    return S, R


def plot(out_png, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S, R = merge(paths)
    ds = sorted({int(k.split("|")[1]) for k in R if k.startswith("base|") and R[k]["n"]})
    variants = ["base", "spectral", "oracle"]

    def m(variant, d, b, q):
        e = S.get(f"{variant}|{d}|{b}")
        return e[q] / e[q + "_n"] if e and e.get(q + "_n") else None

    def ev(b):  # mean evidence in bin (from any variant)
        for k, e in S.items():
            if k.endswith(f"|{b}") and e["n"]:
                return e["n_in"] / e["n"], e["size"] / e["n"]
        return None, None

    nb = len(BINS) - 1
    print("overall recall (mean over seeds):")
    print("  d  params(base) " + " ".join(f"{v:>9s}" for v in variants))
    for d in ds:
        row = []
        for v in variants:
            e = R.get(f"{v}|{d}")
            row.append(f"{e['acc'] / e['n']:9.3f}" if e and e["n"] else " " * 9)
        pb = R[f"base|{d}"]["params"] / R[f"base|{d}"]["n"]
        print(f"{d:3d} {pb:12.0f} " + " ".join(row))
    nmi = R[f"base|{ds[0]}"]["nmi_spec"] / R[f"base|{ds[0]}"]["n"]
    print(f"\nspectral clustering NMI vs true villages: {nmi:.3f}\n")

    print("per evidence bin (n_in = within-village facts):")
    print(f"{'n_in bin':>10s} {'<n_in>':>6s} {'<size>':>6s} {'#vill':>6s} {'jac_spec':>8s} " +
          " ".join(f"emb d={d:<3d}" for d in ds))
    for b in range(nb):
        e_in, sz = ev(b)
        if e_in is None:
            continue
        nv = S[f"base|{ds[0]}|{b}"]["n"] if f"base|{ds[0]}|{b}" in S else 0
        js = m("base", ds[0], b, "jac_spec")
        print(f"{BINS[b]:>4d}-{BINS[b+1]-1:<5d} {e_in:6.1f} {sz:6.1f} {nv:6.0f} {js:8.3f} " +
              " ".join(f"{(m('base', d, b, 'jac_emb') or float('nan')):9.3f}" for d in ds))
    print("\nrecall gain from codes (spectral - base / oracle - base), per bin and d:")
    for d in ds:
        cells = []
        for b in range(nb):
            a0, a1, a2 = m("base", d, b, "acc"), m("spectral", d, b, "acc"), m("oracle", d, b, "acc")
            if a0 is None or a1 is None:
                continue
            cells.append(f"[{BINS[b]}+] {a1 - a0:+.2f}/{(a2 - a0) if a2 is not None else float('nan'):+.2f}")
        print(f"d={d:<3d} " + "  ".join(cells))

    # ---- plot ----
    TEXT, MUTED = "#191919", "#666666"
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED); ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
        ax.set_xscale("log")
    def nvill(b):
        e = S.get(f"base|{ds[0]}|{b}")
        return e["n"] if e else 0
    bs = [b for b in range(nb) if ev(b)[0] is not None and nvill(b) >= 8]  # drop near-empty bins
    xs = [ev(b)[0] for b in bs]

    # panel 1: latent recovery vs evidence
    a1.plot(xs, [m("base", ds[0], b, "jac_spec") for b in bs], "-o", color=ORANGE, lw=2, ms=6,
            label="spectral clustering of the fact graph")
    shades = [0.35, 0.55, 0.75, 1.0]
    sel = [ds[0], ds[len(ds) // 3], ds[2 * len(ds) // 3], ds[-1]]
    for i, d in enumerate(sel):
        a1.plot(xs, [m("base", d, b, "jac_emb") for b in bs], "-o", color=BLUE, lw=2, ms=5,
                alpha=shades[i], label=f"plain transformer embeddings, d={d}")
    a1.axhline(0.075, color=MUTED, lw=1, ls="--")
    a1.text(xs[-1], 0.045, "chance", color=MUTED, fontsize=8.5, ha="right")
    a1.set_xlabel("village evidence: within-village facts in the data", color=TEXT)
    a1.set_ylabel("village recovery (best-match Jaccard)", color=TEXT)
    a1.set_title("Who finds the latent?", color=TEXT, fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)

    # panel 2: recall gain from spectral codes vs evidence, per d
    near = ds[:4]  # gains only exist near capacity: show the smallest widths
    for i, d in enumerate(near):
        g = [(m("spectral", d, b, "acc") or 0) - (m("base", d, b, "acc") or 0) for b in bs]
        a2.plot(xs, g, "-o", color=AQUA, lw=2, ms=5, alpha=shades[i], label=f"d={d}")
    a2.axhline(0, color=MUTED, lw=1)
    a2.set_xlabel("village evidence: within-village facts in the data", color=TEXT)
    a2.set_ylabel("recall gain: spectral codes − plain", color=TEXT)
    a2.set_title("Where does the spectral pre-step pay off?", color=TEXT, fontsize=11, loc="left")
    a2.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, title="model width", title_fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("saved", out_png)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "reduce":
        reduce(sys.argv[2], sys.argv[3:])
    else:
        plot(sys.argv[2], sys.argv[3:])
