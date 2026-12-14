"""Summary figure for the README (docs/summary.png), made only from the CSVs in data/.

    python experiments/make_summary_figure.py

(a) TinyStories BPE bridge, 16M training words: test nats/word of each arm minus plain, paired by seed.
(b) FineWeb, 100M GPT-2 tokens, seed 0: val nats/token minus plain, by training count of the input bigram.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = [
    ("inrand", "random classes\n(same K, sizes)", "#BBBBBB"),
    ("in", "class code\n(full-corpus classes)", "#4C78A8"),
    ("intrain", "class code\n(train-split classes)", "#2E5A87"),
    ("inexact-r2", "learned rank-2 word table\n(param-matched)", "#9C755F"),
    ("inexact", "exact prefix-word table\n(4097 rows)", "#F58518"),
    ("inexclst", "exact table\n+ class code", "#E45756"),
]
BUCKETS = ["0", "1-9", "10-99", "100-999", "1k-10k", "10k-100k", "100k+"]
FW_ARMS = [("bh", "hashed bigram H", "#F58518", "-"), ("bh-bwd1", "H, strong decay", "#F58518", "--"),
           ("bhc", "H + class bigram", "#4C78A8", "-"), ("bhc-bwd1", "H + class bigram, strong decay", "#4C78A8", "--")]


def paired_deltas(df, arm, d):
    base = df[(df.arm == "plain") & (df.d == d)].set_index("seed").test_nats_per_word
    run = df[(df.arm == arm) & (df.d == d)].set_index("seed").test_nats_per_word
    common = base.index.intersection(run.index)
    return (run[common] - base[common]).to_numpy()


def panel_ts(ax):
    df = pd.read_csv(os.path.join(ROOT, "data", "tinystories_bpe_runs.csv"))
    df = df[(df.sweep == "runs_bpe512") & (df.S_Mwords == 16) & (df.layers == 2)]
    y = np.arange(len(ARMS))[::-1]
    for k, (d, marker, off) in enumerate([(64, "o", 0.17), (128, "s", -0.17)]):
        for yi, (arm, _, color) in zip(y, ARMS):
            dl = paired_deltas(df, arm, d)
            m = dl.mean()
            se = dl.std(ddof=1) / np.sqrt(len(dl)) if len(dl) > 1 else 0
            ax.errorbar(m, yi + off, xerr=se, fmt=marker, color=color, ms=7, capsize=3,
                        mfc=color if d == 128 else "white", mew=1.5, label=f"d = {d}" if yi == y[0] else None)
            ax.scatter(dl, np.full(len(dl), yi + off), s=8, color=color, alpha=0.5, zorder=1)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([a[1] for a in ARMS], fontsize=9)
    ax.set_xlabel("Δ test loss vs plain (nats/word, lower is better)")
    ax.set_title("(a) TinyStories, 512-piece BPE, 16M words, 2 layers", fontsize=11, loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#555555", mfc="white", mew=1.5, label="d = 64"),
               plt.Line2D([], [], marker="s", ls="", color="#555555", label="d = 128")]
    ax.legend(handles=handles, loc="upper left", fontsize=9, frameon=False)
    ax.grid(axis="x", alpha=0.3)


def panel_fw(ax):
    df = pd.read_csv(os.path.join(ROOT, "data", "fineweb_runs.csv")).set_index("arm")
    x = np.arange(len(BUCKETS))
    base = np.array([df.loc["plain", f"by_bigram_{b}_mean"] for b in BUCKETS])
    share = np.array([df.loc["plain", f"by_bigram_{b}_n"] for b in BUCKETS], dtype=float)
    share /= share.sum()
    for arm, label, color, ls in FW_ARMS:
        delta = np.array([df.loc[arm, f"by_bigram_{b}_mean"] for b in BUCKETS]) - base
        tot = df.loc[arm, "val_nats_per_token"] - df.loc["plain", "val_nats_per_token"]
        ax.plot(x, delta, ls, marker="o", color=color, lw=1.8, label=f"{label} ({tot:+.3f} overall)")
    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{100 * s:.0f}%" for b, s in zip(BUCKETS, share)], fontsize=9)
    ax.set_xlabel("training count of the input bigram (and share of val tokens)")
    ax.set_ylabel("Δ val loss vs plain (nats/token)")
    ax.set_title("(b) FineWeb, GPT-2 tokens, 100M tokens, d384 × 6 layers, 1 seed", fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.grid(alpha=0.3)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})
    panel_ts(a)
    panel_fw(b)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    out = os.path.join(ROOT, "docs", "summary.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
