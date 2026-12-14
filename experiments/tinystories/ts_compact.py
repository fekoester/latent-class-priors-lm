"""Collect res_*.json of the TinyStories sweep into one compact JSON list (curves dropped, floats rounded)."""
import glob
import json
import sys

out = []
for f in sorted(glob.glob(f"{sys.argv[1]}/res_*.json")):
    r = json.load(open(f))
    r.pop("curve", None)
    for k in ("by_input", "by_target"):
        r[k] = [[x[0]] + [float(f"{y:.6g}") for y in x[1:]] for x in r[k]]
    r = {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in r.items()}
    out.append(r)
json.dump(out, open(sys.argv[2], "w"), separators=(",", ":"))
print(len(out), "runs")
