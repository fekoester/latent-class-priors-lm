"""Stage 0, part 2: the toy's gain table. For each (training count of the target word, single/multi-piece) bucket:
relative word-NLL gain g = 1 - sum NLL_arm / sum NLL_plain, pooled over seeds (paired: same seeds in both arms).
Count = occurrences of the word in that run's training split (cnt_S{S}); pieces from seg_len (512-piece BPE).
usage: python stage0_toygain.py <tinystories_dir> > toygain.json
"""
import json, sys, os
import numpy as np

TS = sys.argv[1]
P = np.load(f"{TS}/data/bpe_prep512.npz")
seg = P["seg_len"]
EDGES = [0, 1, 2, 4, 10, 32, 100, 1000, 10 ** 12]
NAMES = ["0", "1", "2-3", "4-9", "10-31", "32-99", "100-999", "1000+"]


def table(cells, arm):
    num = np.zeros((8, 2)); den = np.zeros((8, 2)); n = np.zeros((8, 2))
    for outdir, d, S, s in cells:
        fa, fp = (f"{TS}/{outdir}/words_{a}_d{d}_S{S}_s{s}.npz" for a in (arm, "plain"))
        if not (os.path.exists(fa) and os.path.exists(fp)):
            continue
        A, Pl = np.load(fa), np.load(fp)
        assert (A["out_n"] == Pl["out_n"]).all()
        b = np.digitize(P[f"cnt_S{S}"], EDGES[1:-1])            # bucket per word id
        m = (seg >= 2).astype(int)
        np.add.at(num, (b, m), A["out_nll"]); np.add.at(den, (b, m), Pl["out_nll"]); np.add.at(n, (b, m), Pl["out_n"])
    g = np.where(den > 0, 1 - num / np.maximum(den, 1e-12), np.nan)
    dabs = np.where(n > 0, (num - den) / np.maximum(n, 1), np.nan)
    return {"g": g.tolist(), "dnll_per_word": dabs.tolist(), "n": n.tolist(), "plain_nll_per_word": (den / np.maximum(n, 1)).tolist()}


out = {"buckets": NAMES, "cols": ["single-piece", "multi-piece"]}
for arm in ("in", "both"):
    out[f"{arm}_d128"] = table([("runs_bpe512", 128, S, s) for S in (1, 4, 16) for s in range(3)], arm)
    out[f"{arm}_d64"] = table([("runs_bpe512", 64, S, s) for S in (1, 4, 16) for s in range(3)], arm)
    out[f"{arm}_d512"] = table([("runs_width", 512, 16, s) for s in range(2)], arm)
json.dump(out, sys.stdout, indent=1)
for k in ("in_d64", "in_d128", "in_d512"):
    print(f"\n{k}: relative gain g [single | multi]   (n words single | multi)", file=sys.stderr)
    for i, nm in enumerate(NAMES):
        g, n = out[k]["g"][i], out[k]["n"][i]
        print(f"  {nm:>8}  {g[0]:+.3f} | {g[1]:+.3f}   ({int(n[0]):>9} | {int(n[1]):>8})", file=sys.stderr)
