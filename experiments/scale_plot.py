"""Analyse the held-out scaling study: merge summaries from several machines, print tables, fit
power laws vs plateaus, and plot.

  python scale_plot.py <out.png> <summary1.json> [summary2.json ...]
"""
import json
import sys

import numpy as np
from scipy.optimize import curve_fit

Q = ["train_acc", "train_loss", "mass", "hit", "nll", "mass_noise", "vll"]
BINS = [(4, 5), (6, 9), (10, 19), (20, 39), (40, 79), (80, 1000)]
VARIANTS = ["base", "base_wd", "bethe", "spec", "oracle"]
LABEL = {"base": "plain", "base_wd": "plain + wd 0.1", "bethe": "Bethe-Hessian codes",
         "spec": "spectral codes (k=32)", "oracle": "oracle codes"}
COLOR = {"base": "#191919", "base_wd": "#f2a600", "bethe": "#00b894", "spec": "#257de0", "oracle": "#f47230"}
BAYES_MASS, BAYES_VLL, CHANCE = 0.8, -(0.8 * np.log(0.8) + 0.2 * np.log(0.2)), 0.107


def merge(files):
    S = {}
    for fn in files:
        for key, e in json.load(open(fn)).items():
            if key not in S:
                S[key] = e
                continue
            m = S[key]
            for st, cols in e["curve"].items():
                if st not in m["curve"]:
                    m["curve"][st] = cols
                else:
                    m["curve"][st] = [[a[0] + b[0], a[1] + b[1], a[2] + b[2]] for a, b in zip(m["curve"][st], cols)]
            m["runs"] += e["runs"]
            for snap, b in e["bins"].items():
                m["bins"][snap] = b if snap not in m["bins"] else \
                    [[x[0] + y[0], x[1] + y[1], x[2] + y[2]] for x, y in zip(m["bins"][snap], b)]
            m["params"] = m["params"] or e["params"]
    return S


def stat(S, v, d, step, q):
    """mean, standard error, n of column q at a checkpoint (None if no runs reached it)."""
    e = S.get(f"{v}|{d}")
    if not e or str(step) not in e["curve"]:
        return None
    n, s, s2 = e["curve"][str(step)][Q.index(q)]
    if n == 0:
        return None
    mean = s / n
    var = max(s2 / n - mean ** 2, 0) * n / max(n - 1, 1)
    return mean, np.sqrt(var / n), n


def run_stat(S, v, d, field):
    """mean, se, n over runs of a per-run summary field (best16k, mass8k, mass_late16k, vll_best16k, ...)."""
    e = S.get(f"{v}|{d}")
    xs = [r[field] for r in e["runs"] if r.get(field) is not None] if e else []
    if not xs:
        return None
    xs = np.array(xs, float)
    return xs.mean(), xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else 0.0, len(xs)


def n_params(v, d):
    """Trainable parameters of a run (fallback for runs that have not finished yet)."""
    import jax
    import toyworld as tw
    F = int(v.split("-F")[1].split("-")[0]) if "-F" in v else 1
    k = {"spec": 32, "oracle": 32, "bethe": 10}.get(v.split("-")[0], 0)
    p = jax.eval_shape(lambda: tw.init_params(jax.random.PRNGKey(0), d, 8 * F, codebook=k))
    n = sum(x.size for x in jax.tree_util.tree_leaves(p))
    return n - (d * k if k else 0)  # fixed-code variants drop the soft-assignment matrix cb_q


def fits(ds, y, se):
    """Excess E(d) = y - floor: compare a pure power law E = A d^-a with a plateau E = c + A d^-a."""
    ds, y, se = map(np.asarray, (ds, y, se))
    se = np.maximum(se, 1e-3)
    pl = lambda d, A, a: A * d ** -a
    pp = lambda d, c, A, a: c + A * d ** -a
    out = {}
    try:
        p1, c1 = curve_fit(pl, ds, y, p0=(y[0] * ds[0] ** 0.5, 0.5), sigma=se, absolute_sigma=True, maxfev=20000)
        chi1 = (((y - pl(ds, *p1)) / se) ** 2).sum()
        out["power"] = dict(A=p1[0], a=p1[1], a_se=np.sqrt(c1[1, 1]), chi2=chi1, dof=len(ds) - 2)
    except Exception as ex:  # noqa: BLE001
        out["power"] = dict(err=str(ex))
    if len(ds) >= 4:
        try:
            p2, c2 = curve_fit(pp, ds, y, p0=(y[-1] / 2, y[0] * ds[0] ** 0.5, 0.5), sigma=se, absolute_sigma=True,
                               bounds=([0, 0, 0], [np.inf, np.inf, 5]), maxfev=20000)
            chi2 = (((y - pp(ds, *p2)) / se) ** 2).sum()
            out["plateau"] = dict(c=p2[0], c_se=np.sqrt(c2[0, 0]), A=p2[1], a=p2[2], a_se=np.sqrt(c2[2, 2]),
                                  chi2=chi2, dof=len(ds) - 3)
        except Exception as ex:  # noqa: BLE001
            out["plateau"] = dict(err=str(ex))
    return out


def main(png, files):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = merge(files)
    ds = sorted({int(k.split("|")[1]) for k in S})
    for key, e in S.items():
        if not e["params"]:
            v, d = key.split("|")
            e["params"] = n_params(v, int(d))
    T = int(dict(a.split("=") for a in sys.argv if a.startswith("T=")).get("T", 16000))

    print(f"   chance mass {CHANCE}, Bayes mass {BAYES_MASS}, Bayes vll {BAYES_VLL:.3f} nats")
    print("params: " + ", ".join(f"{k}={S[k]['params']}" for k in sorted(S, key=lambda k: (k.split('|')[0], int(k.split('|')[1])))))
    for TT, qs in ((T, ("mass", "vll", "mass_noise", "nll", "train_acc")), (4000, ("mass", "vll")), (8000, ("mass", "vll"))):
        print(f"\n== at {TT} steps (mean ± se (n runs))")
        for q in qs:
            print(f"\n{q:9s}" + "".join(f"{d:>16d}" for d in ds))
            for v in VARIANTS:
                row = ""
                for d in ds:
                    s = stat(S, v, d, TT, q)
                    row += f"{s[0]:9.3f}±{s[1]:.3f}({s[2]})" if s else f"{'':>16s}"
                if row.strip():
                    print(f"{v:9s}{row}")

    print("\n== per-run summaries (mean ± se (n)): best = max over checkpoints <= 16k (early-stopping bound),"
          " late = median over steps 12k-16k")
    for field in ("best16k", "mass8k", "mass_late16k", "vll_best16k"):
        print(f"\n{field:12s}" + "".join(f"{d:>16d}" for d in ds))
        for v in VARIANTS:
            row = ""
            for d in ds:
                s = run_stat(S, v, d, field)
                row += f"{s[0]:9.3f}±{s[1]:.3f}({s[2]})" if s else f"{'':>16s}"
            if row.strip():
                print(f"{v:12s}{row}")

    lr_keys = sorted({k.split("|")[0] for k in S if "-lr" in k})
    if lr_keys:
        print("\n== learning-rate sweep (default lr 3e-3): mass / vll at 2k, 8k steps")
        for d in ds:
            for v in ["base", "oracle"] + lr_keys:
                if f"{v}|{d}" not in S or (v in ("base", "oracle") and not any(f"{x}|{d}" in S for x in lr_keys)):
                    continue
                vals = [stat(S, v, d, st, q) for st in (2000, 8000) for q in ("mass", "vll")]
                print(f"d={d:4d} {v:16s} " + "  ".join("-" if x is None else f"{x[0]:.3f}({x[2]})" for x in vals))

    if any("-F" in k for k in S):
        print("\n== data scaling: F x facts per name (F=1 = main grid); per-run best mass within 4k steps")
        for d in ds:
            for v in ("base", "oracle", "spec"):
                row = []
                for F in (1, 2, 4, 8):
                    key = v if F == 1 else f"{v}-F{F}"
                    m = run_stat(S, key, d, "best4k")
                    row.append(f"F{F}: -" if not m else f"F{F}: {m[0]:.3f}±{m[1]:.3f}({m[2]})")
                if sum(not r.endswith("-") for r in row) > 1:
                    print(f"d={d:4d} {v:7s} " + "  ".join(row))

    print("\n== fits of the excess over Bayes vs width (d >= 16), per-run best over <= 16k steps")
    fit_res = {}
    for v in VARIANTS:
        for q, field in (("mass", "best16k"), ("vll", "vll_best16k")):
            pts = [(d, run_stat(S, v, d, field)) for d in ds if d >= 16]
            pts = [(d, s) for d, s in pts if s]
            if len(pts) < 3:
                continue
            dd = [d for d, _ in pts]
            y = [BAYES_MASS - s[0] if q == "mass" else s[0] - BAYES_VLL for _, s in pts]
            f = fits(dd, y, [s[1] for _, s in pts])
            fit_res[(v, q)] = (dd, y, f)
            pw, pt = f.get("power", {}), f.get("plateau", {})
            msg = f"{v:8s} {q:4s} d={dd}: "
            if "a" in pw:
                msg += f"power law a={pw['a']:.3f}±{pw['a_se']:.3f} chi2/dof={pw['chi2']:.1f}/{pw['dof']}"
            if "c" in pt:
                msg += f" | plateau c={pt['c']:.3f}±{pt['c_se']:.3f} a={pt['a']:.2f} chi2/dof={pt['chi2']:.1f}/{pt['dof']}"
            print(msg)

    print("\n== gaps (per-run best <= 16k): oracle - plain, spec - plain, plain/oracle excess over chance")
    for d in ds:
        b, o, sp = (run_stat(S, v, d, "best16k") for v in ("base", "oracle", "spec"))
        if b and o:
            r = (b[0] - CHANCE) / (o[0] - CHANCE)
            print(f"d={d:4d}  oracle-plain {o[0] - b[0]:+.3f}  " + (f"spec-plain {sp[0] - b[0]:+.3f}  " if sp else "") +
                  f"plain/oracle {r:.2f}")

    print("\n== late-time trend: mass at 4k / 16k / 64k steps")
    for v in ("base", "base_wd", "spec", "oracle"):
        for d in ds:
            vals = [stat(S, v, d, st, "mass") for st in (4000, 16000, 32000, 64000)]
            if vals[1] and (vals[2] or vals[3]):
                print(f"{v:8s} d={d:4d}  " + "  ".join("-" if x is None else f"{x[0]:.3f}({x[2]})" for x in vals))

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    a = ax[0, 0]
    for v in VARIANTS:
        for field, ls, lab in (("best16k", "-", LABEL[v]), ("mass_late16k", ":", None)):
            pts = [(d, run_stat(S, v, d, field)) for d in ds]
            pts = [(d, s) for d, s in pts if s]
            if pts:
                a.errorbar([d for d, _ in pts], [s[0] for _, s in pts], yerr=[s[1] for _, s in pts], marker="o",
                           ls=ls, color=COLOR[v], label=lab, capsize=3, alpha=1 if ls == "-" else 0.5)
    a.axhline(BAYES_MASS, color="#666666", ls="--", lw=1); a.text(ds[0], BAYES_MASS + 0.01, "Bayes", fontsize=8)
    a.axhline(CHANCE, color="#666666", ls=":", lw=1); a.text(ds[0], CHANCE + 0.01, "chance", fontsize=8)
    a.set_xscale("log", base=2); a.set_xticks(ds); a.set_xticklabels(ds); a.set_ylim(0, 0.9)
    a.set_xlabel("width d"); a.set_ylabel("held-out mass on own village")
    a.set_title("(a) vs width: best over 16k steps (solid), late median (dotted)")
    a.legend(fontsize=8, loc="lower right")

    a = ax[0, 1]
    for v in VARIANTS:
        if (v, "vll") not in fit_res:
            continue
        dd, y, f = fit_res[(v, "vll")]
        a.loglog(dd, y, "o", color=COLOR[v], label=LABEL[v])
        x = np.geomspace(min(dd), max(dd) * 4, 50)
        if "a" in f.get("power", {}):
            a.loglog(x, f["power"]["A"] * x ** -f["power"]["a"], "-", color=COLOR[v], lw=1)
        if "c" in f.get("plateau", {}):
            p = f["plateau"]
            a.loglog(x, p["c"] + p["A"] * x ** -p["a"], "--", color=COLOR[v], lw=1)
    a.set_xlabel("width d"); a.set_ylabel("village log loss - Bayes (nats)")
    a.set_title("(b) Excess loss vs width: power law (solid) vs plateau (dashed)")
    a.legend(fontsize=8)

    a = ax[0, 2]
    cmap = plt.get_cmap("viridis")
    for i, d in enumerate(ds):
        for v, ls in (("base", "-"), ("oracle", ":")):
            e = S.get(f"{v}|{d}")
            if not e:
                continue
            st = sorted(int(s) for s in e["curve"])
            y = [stat(S, v, d, s, "mass") for s in st]
            a.semilogx(st, [x[0] for x in y], ls, color=cmap(i / max(len(ds) - 1, 1)),
                       label=f"d={d}" if v == "base" else None)
    a.axhline(BAYES_MASS, color="#666666", ls="--", lw=1)
    a.set_xlabel("training step"); a.set_ylabel("held-out mass on own village")
    a.set_title("(c) Plain (solid) vs oracle codes (dotted) over training")
    a.legend(fontsize=8, ncol=2)

    a = ax[1, 0]
    for v in ("base", "spec", "oracle"):
        xs, ys = [], []
        for d in ds:
            e = S.get(f"{v}|{d}")
            if not e or not e["params"]:
                continue
            for s in e["curve"]:
                m = stat(S, v, d, int(s), "mass")
                xs.append(e["params"] * int(s)); ys.append(m[0])
        if xs:
            o = np.argsort(xs)
            xs, ys = np.array(xs)[o], np.array(ys)[o]
            a.semilogx(xs, ys, ".", color=COLOR[v], alpha=0.35)
            a.semilogx(xs, np.maximum.accumulate(ys), "-", color=COLOR[v], label=LABEL[v] + " frontier")
    a.set_xlabel("parameters x steps (compute proxy)"); a.set_ylabel("held-out mass on own village")
    a.set_title("(d) Compute frontier"); a.legend(fontsize=8)

    a = ax[1, 1]
    x = np.arange(len(BINS))
    for i, d in enumerate(ds):
        e = S.get(f"base|{d}")
        if e and str(T) in e["bins"]:
            b = np.array(e["bins"][str(T)])
            a.plot(x, b[:, 1] / np.maximum(b[:, 0], 1), "o-", color=cmap(i / max(len(ds) - 1, 1)), label=f"plain d={d}")
    for v in ("oracle",):
        for d in ds[-2:]:
            e = S.get(f"{v}|{d}")
            if e and str(T) in e["bins"]:
                b = np.array(e["bins"][str(T)])
                a.plot(x, b[:, 1] / np.maximum(b[:, 0], 1), "s--", color=COLOR[v], alpha=0.5 + 0.5 * (d == ds[-1]),
                       label=f"oracle d={d}")
    a.axhline(BAYES_MASS, color="#666666", ls="--", lw=1)
    a.set_xticks(x); a.set_xticklabels([f"{lo}-{hi}" if hi < 1000 else f"{lo}+" for lo, hi in BINS])
    a.set_xlabel("village size"); a.set_ylabel("held-out mass on own village")
    a.set_title(f"(e) By village size, {T // 1000}k steps"); a.legend(fontsize=7, ncol=2)

    a = ax[1, 2]
    for v in VARIANTS:
        pts = [(d, stat(S, v, d, T, "mass_noise")) for d in ds]
        pts = [(d, s) for d, s in pts if s]
        if pts:
            a.plot([d for d, _ in pts], [s[0] for _, s in pts], "o-", color=COLOR[v], label=LABEL[v])
    a.axhline(BAYES_MASS, color="#666666", ls="--", lw=1)
    a.set_xscale("log", base=2); a.set_xticks(ds); a.set_xticklabels(ds)
    a.set_xlabel("width d"); a.set_ylabel("mass on own village, held-out NOISE facts")
    a.set_title("(f) Calibration check: Bayes puts 0.8 here too"); a.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print("wrote", png)


if __name__ == "__main__":
    main(sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("T=")])
