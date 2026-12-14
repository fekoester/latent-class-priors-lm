"""Diagnose why spectral recovery of large villages drops in the Zipf world.

Compares clustering methods on the fact graph (no training involved):
  normadj  : top-k eigenvectors of D^-1/2 A D^-1/2, row-normalised, k-means (what zipfworld.py used), k = 32
  regular  : regularised spectral clustering (A + tau/n, tau = mean degree; Amini et al. 2013), k = 32
  bethe    : Bethe Hessian H(r) = (r^2-1) I - r A + D, r = sqrt(<d^2>/<d> - 1) (Saade, Krzakala, Zdeborova 2014);
             k = number of negative eigenvalues (estimated, not given), k-means on those eigenvectors
  bethe32  : lowest 32 Bethe Hessian eigenvectors (k given)
  bethe_rec: recursive Bethe Hessian; every part is re-split while its induced subgraph still has >= 2
             negative eigenvalues (each split is a detectability test), so k is estimated
Per village we report: best-match Jaccard, completeness (share of the village in its largest cluster),
and purity of that cluster (share of its members from the village).
"""
import sys

import numpy as np

import toyworld as tw
import zipfworld as zw

V = zw.V


def adjacency(X, Y):
    A = np.zeros((V, V))
    np.add.at(A, (X, Y), 1.0)
    A = A + A.T
    np.fill_diagonal(A, 0)
    return (A > 0).astype(float)  # simple graph


def cluster(A, method, k, rng):
    if method in ("normadj", "regular"):
        if method == "regular":
            A = A + A.sum(1).mean() / V
        dinv = 1.0 / np.sqrt(A.sum(1) + 1e-9)
        w, U = np.linalg.eigh(dinv[:, None] * A * dinv[None, :])
        Z = U[:, -k:]
    elif method in ("bethe", "bethe32"):
        d = A.sum(1)
        r = np.sqrt((d ** 2).mean() / d.mean() - 1)
        H = (r ** 2 - 1) * np.eye(V) - r * A + np.diag(d)
        w, U = np.linalg.eigh(H)
        if method == "bethe":
            k = max(int((w < 0).sum()), 2)
        Z = U[:, :k]
    elif method == "bethe_rec":
        pred = bethe_recursive(A, np.arange(len(A)), rng)
        return pred, len(np.unique(pred))
    else:
        raise ValueError(method)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return tw.kmeans(Z, k, rng), k


def bethe_split(A, rng):
    """Split a graph with the Bethe Hessian; returns labels, or None if it detects no structure (k<2)."""
    d = A.sum(1)
    if len(A) < 8 or d.mean() < 1e-9:
        return None
    m2 = (d ** 2).mean() / d.mean() - 1
    if m2 <= 1:
        return None
    r = np.sqrt(m2)
    H = (r ** 2 - 1) * np.eye(len(A)) - r * A + np.diag(d)
    w, U = np.linalg.eigh(H)
    k = int((w < 0).sum())
    if k < 2:
        return None
    Z = U[:, :k]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return tw.kmeans(Z, k, rng)


def bethe_recursive(A, idx, rng, depth=0):
    """Recursive Bethe Hessian: split, then re-test every part on its induced subgraph until
    no part shows a negative non-trivial eigenvalue (each split is a detectability test)."""
    lab = bethe_split(A[np.ix_(idx, idx)], rng) if depth < 6 else None
    if lab is None or len(np.unique(lab)) < 2:
        return np.zeros(len(A), int) if depth == 0 else {tuple(idx): 0}
    parts = {}
    for c in np.unique(lab):
        sub = idx[lab == c]
        res = bethe_recursive(A, sub, rng, depth + 1)
        if isinstance(res, dict):
            parts.update(res)
        else:
            parts[tuple(sub)] = 0
    if depth > 0:
        return parts
    pred = np.empty(len(A), int)
    for i, members in enumerate(parts):
        pred[list(members)] = i
    return pred


def per_village(true, pred):
    out = []
    for v in range(true.max() + 1):
        a = true == v
        cs, cnt = np.unique(pred[a], return_counts=True)
        c = cs[cnt.argmax()]
        b = pred == c
        out.append(dict(size=int(a.sum()), jac=(a & b).sum() / (a | b).sum(),
                        compl=cnt.max() / a.sum(), purity=(a & b).sum() / b.sum(),
                        n_clusters=len(cs)))
    return out


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    bins = [(4, 5), (6, 9), (10, 19), (20, 39), (40, 79), (80, 1000)]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["normadj", "regular", "bethe", "bethe32"]
    for method in methods:
        rows, ks, nmis = [], [], []
        for s in seeds:
            X, R, Y, noise, vo = zw.make_zipf_world(np.random.default_rng(5000 + s))
            A = adjacency(X, Y)
            pred, k = cluster(A, method, zw.C, np.random.default_rng(s))
            ks.append(k); nmis.append(tw.nmi_score(vo, pred))
            rows += per_village(vo, pred)
        print(f"\n== {method}: k used = {np.mean(ks):.1f} (true 32), NMI = {np.mean(nmis):.3f}")
        print(f"{'size':>9s} {'#':>4s} {'jaccard':>8s} {'complete':>9s} {'purity':>7s} {'#clusters it spans':>19s}")
        for lo, hi in bins:
            sel = [r for r in rows if lo <= r["size"] <= hi]
            if sel:
                f = lambda q: np.mean([r[q] for r in sel])
                print(f"{lo:>4d}-{hi:<4d} {len(sel):4d} {f('jac'):8.3f} {f('compl'):9.3f} {f('purity'):7.3f} {f('n_clusters'):19.1f}")
