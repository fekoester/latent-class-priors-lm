"""Summary of all BPE-bridge arms by (S, d): mean test nats/word, n seeds, seed-paired delta vs the plain model of
the same depth (+- sd over seeds), params. usage: python overnight_summary.py"""
import glob, json, os
import numpy as np
R = {}
for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_bpe512/res_*.json")):
    j = json.load(open(f))
    R.setdefault((j["S"], j["d"], j["variant"]), {})[j["seed"]] = j
ORDER = ["plain", "in", "intrain", "inrand", "inexact", "inexcls", "inexclst", "inexact-r2", "inexact-wd1", "inexact-wd4",
         "inexact-wd16", "inexact-dr30", "inexact-dr60", "inexclst-wd4", "inexclst-wd16"]
for S in (1, 4, 16):
    for d in (64, 128, 256):
        arms = sorted({a for (s, dd, a) in R if s == S and dd == d and a not in ("aux", "both")},
                      key=lambda a: (a.endswith("L4"), ORDER.index(a.replace("-L4", "")) if a.replace("-L4", "") in ORDER else 99, a))
        if not arms:
            continue
        print(f"S{S} d{d}")
        for a in arms:
            r = R[(S, d, a)]
            ref = R.get((S, d, "plain-L4" if a.endswith("L4") else "plain"), {})
            m = np.mean([v["test_nll"] for v in r.values()])
            dl = [r[s]["test_nll"] - ref[s]["test_nll"] for s in r if s in ref]
            sd = np.std(dl, ddof=1) if len(dl) > 1 else 0
            p = next(iter(r.values()))["params"]
            print(f"   {a:<20} {m:.4f} [{len(r)}]  " + (f"{np.mean(dl):+.4f} +- {sd:.4f}" if dl and not a.startswith("plain") else " " * 17)
                  + f"   {p / 1e3:7.0f}k")
