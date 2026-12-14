"""Reduce heldout_scale.py output to a small, mergeable summary (run where the results are).

  python scale_reduce.py <outdir> <summary.json>

Per (variant, d) and log-spaced checkpoint step, for each curve column (train_acc, train_loss, mass,
hit, nll, mass_noise, vll): number of runs, sum and sum of squares (in-progress runs count up to the
step they have reached). Per village-size bin at the 16k / 64k snapshots: test facts, mass, chance.
"""
import glob
import json
import os
import sys
from collections import defaultdict

STEPS = [250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000, 48000, 64000]
BINS = [(4, 5), (6, 9), (10, 19), (20, 39), (40, 79), (80, 1000)]
COLS = ["step", "train_acc", "train_loss", "mass", "hit", "nll", "mass_noise", "vll"]
Q = COLS[1:]


def main(outdir, out):
    meta = {}  # run -> latest finished result (snaps, sizes, params, ...)
    for fn in glob.glob(f"{outdir}/res_*.json"):
        r = json.load(open(fn))
        run = f'{r["variant"]}_d{r["d"]}_s{r["seed"]}'
        if run not in meta or r["T"] > meta[run]["T"]:
            meta[run] = r
    chance_by_seed = {r["seed"]: r["chance_mass"] for r in meta.values()}
    S = defaultdict(lambda: dict(curve={}, runs=[], bins={}, params=None, k=[], nmi=[]))
    for fn in glob.glob(f"{outdir}/prog_*.json"):
        p = json.load(open(fn))
        run = f'{p["variant"]}_d{p["d"]}_s{p["seed"]}'
        key = f'{p["variant"]}|{p["d"]}'
        e = S[key]
        cur = {c[0]: c for c in p["curve"]}
        for st in STEPS:
            if st in cur:
                c = cur[st]
                a = e["curve"].setdefault(str(st), [[0, 0.0, 0.0] for _ in Q])  # per column: n, sum, sum sq
                for j in range(len(Q)):
                    if len(c) > j + 1:
                        a[j][0] += 1; a[j][1] += c[j + 1]; a[j][2] += c[j + 1] ** 2
        last = p["curve"][-1] if p["curve"] else None
        upto = lambda T: [c for c in p["curve"] if c[0] <= T]
        best = lambda T: max(upto(T), key=lambda c: c[3]) if upto(T) else None
        vbest = lambda T: min((c for c in upto(T) if len(c) > 7), key=lambda c: c[7], default=None)
        e["runs"].append(dict(
            seed=p["seed"], it=p["it"], mass_last=last and last[3],
            mass16k=cur[16000][3] if 16000 in cur else None, mass8k=cur[8000][3] if 8000 in cur else None,
            # early-stopping upper bound (selected on the test set itself) up to 8k / 16k / all steps
            best4k=best(4000) and best(4000)[3], best8k=best(8000) and best(8000)[3], best16k=best(16000) and best(16000)[3], best=best(10 ** 9)[3] if last else None,
            beststep=best(10 ** 9)[0] if last else None,
            vll_best16k=vbest(16000) and vbest(16000)[7],
            # robust late value: median over the last quarter of the first 16k steps
            mass_late16k=float(sorted(c[3] for c in upto(16000) if c[0] > 12000)[len([c for c in upto(16000) if c[0] > 12000]) // 2])
            if p["it"] >= 16000 else None,
            chance=chance_by_seed.get(p["seed"])))
        r = meta.get(run)
        if r:
            e["params"], = {r["params"]}
            e["k"].append(r["k"]); e["nmi"].append(r["nmi"])
            for snap, rows in r["snaps"].items():
                if snap not in ("16000", "64000", "32000", "4000"):
                    continue
                b = e["bins"].setdefault(snap, [[0, 0.0, 0.0] for _ in BINS])
                for v, (n, mass, hit) in enumerate(rows):
                    size = r["sizes"][v]
                    i = next(j for j, (lo, hi) in enumerate(BINS) if lo <= size <= hi)
                    b[i][0] += n; b[i][1] += mass; b[i][2] += n * size / 512
    rnd = lambda x: (round(x, 5) if isinstance(x, float) else
                     [rnd(y) for y in x] if isinstance(x, list) else
                     {k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else x)
    json.dump(rnd(dict(S)), open(out, "w"), separators=(",", ":"))
    print(out, os.path.getsize(out), "bytes,", {k: len(v["runs"]) for k, v in sorted(S.items())})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
