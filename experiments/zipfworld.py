"""Zipf village world: where does gradient descent stop finding latents, and does a spectral pre-step still find them?

World (degree-corrected stochastic block model with Zipf statistics):
  - 512 names in C = 32 hidden villages with Zipf sizes (s_k ~ 1/k, min 4): ~126 down to 4.
  - Name popularity is Zipf: name x has r_x facts (relations 0..r_x-1), P(r) ~ r^-1.5 on 1..8.
  - Each fact X -rel-> Y: with prob 1-eps, Y is uniform inside X's village; with prob eps (noise),
    Y is uniform outside it. The noise gives a real detectability threshold.

Variants: base (plain transformer), spectral (fixed codes from spectral clustering of the fact graph),
oracle (fixed codes = true villages). Per village we record: recall, spectral recovery (best-match
Jaccard), and for `base` whether the learned embeddings contain the village (k-means on them).

Usage: python zipfworld.py <variant> <out.jsonl> <d1,d2,...> <seed0,seed1,...>
"""
import json
import math
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import toyworld as tw

V, C, R_MAX, EPS = 512, 32, 8, 0.2


def zipf_sizes(n=V, k=C, a=1.0, smin=4):
    w = 1.0 / np.arange(1, k + 1) ** a
    s = np.maximum(np.floor(n * w / w.sum()).astype(int), smin)
    s[0] += n - s.sum()
    return s


def make_zipf_world(rng, F=1):
    """F multiplies every name's number of facts (same villages and popularity; F = 1 is the default world)."""
    sizes = zipf_sizes()
    village_of = np.repeat(np.arange(C), sizes)[rng.permutation(V)]
    members = [np.flatnonzero(village_of == v) for v in range(C)]
    p_r = 1.0 / np.arange(1, R_MAX + 1) ** 1.5
    r_x = rng.choice(np.arange(1, R_MAX + 1), size=V, p=p_r / p_r.sum())
    X, REL, Y, noise = [], [], [], []
    for x in range(V):
        for r in range(r_x[x] * F):
            if rng.random() < EPS:
                out = np.flatnonzero(village_of != village_of[x])
                y, nz = rng.choice(out), True
            else:
                y, nz = rng.choice(members[village_of[x]]), False
            X.append(x); REL.append(r); Y.append(y); noise.append(nz)
    return np.array(X), np.array(REL), np.array(Y), np.array(noise), village_of


def best_jaccard(true_lab, pred_lab):
    """For each true village: max Jaccard overlap with any predicted cluster."""
    out = []
    for v in range(true_lab.max() + 1):
        a = true_lab == v
        out.append(max(((a & (pred_lab == c)).sum() / (a | (pred_lab == c)).sum())
                       for c in np.unique(pred_lab)))
    return np.array(out)


def run(variant, d, seed, max_steps=8000, lr=3e-3):
    rng = np.random.default_rng(5000 + seed)
    Xn, RELn, Yn, noise, village_of = make_zipf_world(rng)
    spec = tw.spectral_clusters(Xn, Yn, C, np.random.default_rng(seed))
    X, REL, Y = map(jnp.asarray, (Xn, RELn, Yn))

    params = tw.init_params(jax.random.PRNGKey(seed), d, R_MAX, codebook=C if variant != "base" else 0)
    if variant != "base":
        params.pop("cb_q")
        params["cb_fixed"] = jax.nn.one_hot(jnp.asarray(village_of if variant == "oracle" else spec), C)
    P = tw.n_params(params)
    opt = optax.adam(lr)
    state = opt.init(params)

    def loss_fn(p):
        logits = tw.forward(p, X, REL)
        return optax.softmax_cross_entropy_with_integer_labels(logits, Y).mean(), logits

    @jax.jit
    def step(p, s):
        (l, _), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s

    @jax.jit
    def correct(p):
        return tw.forward(p, X, REL).argmax(-1) == Y

    t0 = time.time()
    best_acc, best_corr = -1.0, None
    for it in range(1, max_steps + 1):
        params, state = step(params, state)
        if it % 100 == 0:
            c = np.asarray(correct(params))
            if c.mean() > best_acc:
                best_acc, best_corr = c.mean(), c
            if c.all():
                break

    per_v = []
    jac_spec = best_jaccard(village_of, spec)
    jac_emb = None
    if variant == "base":  # does the plain model's own embedding geometry contain the villages?
        E = np.asarray(params["name_emb"])
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        jac_emb = best_jaccard(village_of, tw.kmeans(E, C, np.random.default_rng(seed)))
    for v in range(C):
        m = village_of[Xn] == v
        per_v.append(dict(
            v=v, size=int((village_of == v).sum()), n_facts=int(m.sum()),
            n_in=int((m & ~noise).sum()),
            acc=float(best_corr[m].mean()) if m.any() else None,
            acc_in=float(best_corr[m & ~noise].mean()) if (m & ~noise).any() else None,
            jac_spec=float(jac_spec[v]),
            jac_emb=None if jac_emb is None else float(jac_emb[v]),
        ))
    return dict(variant=variant, d=d, seed=seed, params=P, n_facts=int(len(Yn)),
                acc=float(best_acc), nmi_spec=round(float(tw.nmi_score(village_of, spec)), 3),
                steps=it, secs=round(time.time() - t0, 1), villages=per_v)


if __name__ == "__main__":
    variant, out = sys.argv[1], sys.argv[2]
    ds = [int(x) for x in sys.argv[3].split(",")]
    seeds = [int(x) for x in sys.argv[4].split(",")]
    with open(out, "a") as f:
        for d in ds:
            for s in seeds:
                res = run(variant, d, s)
                print(json.dumps({k: v for k, v in res.items() if k != "villages"}), flush=True)
                f.write(json.dumps(res) + "\n")
                f.flush()
