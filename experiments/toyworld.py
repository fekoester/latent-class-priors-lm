"""Toy world: "X <rel> Y" facts over 512 names.

How many parameters does a tiny transformer need to memorise a fact table,
and does it exploit structure (symmetry, shared latent "villages")?

Compares the transformer to the MDL / entropy bound K of each world.

Worlds (V = 512 names):
  random  : R relations, each X -> uniform random Y.            K = 512*9*R bits
  village : 16 hidden villages of 32; each relation maps X to a
            random member of X's village.                       K = log2(#village partitions) + 512*5*R
  matching: one symmetric relation, a random perfect matching.  K = log2(511!!)

Usage: python toyworld.py <world> <R> <out.jsonl> [d1,d2,...] [seeds] [weight_decay] [base|cb|cb_ent]
"""
import json
import math
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

V = 512
N_VILLAGES, VILLAGE_SIZE = 16, 32


def log2_fact(n):
    return math.lgamma(n + 1) / math.log(2)


def make_world(world, R, rng):
    """Returns (X, REL, Y) int arrays, the true description length K in bits, and true villages (or None)."""
    xs, rels, ys = [], [], []
    village_of = None
    if world == "random":
        for r in range(R):
            y = rng.integers(0, V, size=V)
            xs.append(np.arange(V)); rels.append(np.full(V, r)); ys.append(y)
        K = V * math.log2(V) * R
    elif world == "village":
        perm = rng.permutation(V)
        village_of = np.empty(V, dtype=int)
        members = perm.reshape(N_VILLAGES, VILLAGE_SIZE)
        for v, mem in enumerate(members):
            village_of[mem] = v
        for r in range(R):
            pick = rng.integers(0, VILLAGE_SIZE, size=V)
            y = members[village_of, pick]
            xs.append(np.arange(V)); rels.append(np.full(V, r)); ys.append(y)
        # unlabeled partition of 512 into 16 groups of 32
        K_villages = log2_fact(V) - N_VILLAGES * log2_fact(VILLAGE_SIZE) - log2_fact(N_VILLAGES)
        K = K_villages + V * math.log2(VILLAGE_SIZE) * R
    elif world == "matching":
        assert R == 1
        perm = rng.permutation(V)
        y = np.empty(V, dtype=int)
        a, b = perm[0::2], perm[1::2]
        y[a], y[b] = b, a
        xs.append(np.arange(V)); rels.append(np.zeros(V, dtype=int)); ys.append(y)
        # log2 of (V-1)!! = V! / (2^(V/2) (V/2)!)
        K = log2_fact(V) - (V // 2) - log2_fact(V // 2)
    else:
        raise ValueError(world)
    return (np.concatenate(xs), np.concatenate(rels), np.concatenate(ys)), K, village_of


# ---------------- tiny transformer (pre-LN, 2 layers, tied name embeddings) ----------------

def init_params(key, d, R, n_layers=2, codebook=0):
    ks = jax.random.split(key, 4 + 6 * n_layers)
    s = 1.0 / math.sqrt(d)
    p = {
        "name_emb": jax.random.normal(ks[0], (V, d)) * s,
        "rel_emb": jax.random.normal(ks[1], (R, d)) * s,
        "pos": jax.random.normal(ks[2], (2, d)) * s,
        "lnf": jnp.ones(d),
        "layers": [],
    }
    if codebook:  # shared discrete-latent slot: C codes, soft-assigned from each name embedding
        kq, kv = jax.random.split(ks[3])
        p["cb_q"] = jax.random.normal(kq, (d, codebook)) * s
        p["cb_v"] = jax.random.normal(kv, (codebook, d)) * s
    for i in range(n_layers):
        k = ks[4 + 6 * i: 4 + 6 * (i + 1)]
        p["layers"].append({
            "ln1": jnp.ones(d), "ln2": jnp.ones(d),
            "wqkv": jax.random.normal(k[0], (d, 3 * d)) * s,
            "wo": jax.random.normal(k[1], (d, d)) * s,
            "w1": jax.random.normal(k[2], (d, 4 * d)) * s,
            "w2": jax.random.normal(k[3], (4 * d, d)) * (s / 2),
        })
    return p


def n_params(p):
    """Trainable parameters (a fixed assignment table is not counted; its label cost is reported separately)."""
    return sum(x.size for k, x in p.items() if k != "cb_fixed" for x in jax.tree_util.tree_leaves(x))


def spectral_clusters(X, Y, k, rng):
    """Unsupervised: cluster names by the top-k eigenvectors of the normalised fact-graph adjacency, then k-means."""
    A = np.zeros((V, V))
    np.add.at(A, (X, Y), 1.0)
    A = A + A.T
    dinv = 1.0 / np.sqrt(A.sum(1) + 1e-9)
    Kn = dinv[:, None] * A * dinv[None, :]
    w, U = np.linalg.eigh(Kn)
    Z = U[:, -k:]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return kmeans(Z, k, rng)


def kmeans(Z, k, rng, restarts=10, iters=50):
    """k-means with k-means++ init; returns labels of the lowest-inertia restart."""
    n = Z.shape[0]
    best, best_in = None, np.inf
    for _ in range(restarts):
        C = [Z[rng.integers(n)]]
        for _ in range(k - 1):
            d2 = np.min(((Z[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
            C.append(Z[rng.choice(n, p=d2 / d2.sum())])
        C = np.array(C)
        for _ in range(iters):
            lab = ((Z[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C = np.array([Z[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        inertia = ((Z - C[lab]) ** 2).sum()
        if inertia < best_in:
            best, best_in = lab, inertia
    return best


def ln(x, g):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g


def name_embeddings(p):
    """Returns effective name embeddings E' = E + softmax(E Q) V and the code assignments."""
    E = p["name_emb"]
    if "cb_fixed" in p:  # fixed (non-trainable) one-hot assignment: oracle or spectral clustering
        a = jax.lax.stop_gradient(p["cb_fixed"])
        return E + a @ p["cb_v"], a
    if "cb_q" not in p:
        return E, None
    a = jax.nn.softmax(E @ p["cb_q"] * math.sqrt(E.shape[-1]), axis=-1)
    return E + a @ p["cb_v"], a


def forward(p, X, REL):
    E, _ = name_embeddings(p)
    h = jnp.stack([E[X], p["rel_emb"][REL]], axis=1) + p["pos"]  # (B, 2, d)
    d = h.shape[-1]
    mask = jnp.tril(jnp.ones((2, 2), bool))
    for L in p["layers"]:
        a = ln(h, L["ln1"])
        q, k, v = jnp.split(a @ L["wqkv"], 3, axis=-1)
        att = jnp.einsum("bid,bjd->bij", q, k) / math.sqrt(d)
        att = jax.nn.softmax(jnp.where(mask, att, -1e9), axis=-1)
        h = h + jnp.einsum("bij,bjd->bid", att, v) @ L["wo"]
        h = h + jax.nn.gelu(ln(h, L["ln2"]) @ L["w1"]) @ L["w2"]
    out = ln(h[:, -1], p["lnf"])
    return out @ E.T  # (B, V) logits over names (tied)


def run(world, R, d, seed, max_steps=8000, lr=3e-3, wd=0.0, variant="base"):
    rng = np.random.default_rng(1000 + seed)
    (X, REL, Y), K, villages = make_world(world, R, rng)
    codebook = N_VILLAGES if variant.startswith("cb") or variant in ("oracle", "spectral") else 0
    ent_w = 0.05 if variant == "cb_ent" else 0.0
    X, REL, Y = map(jnp.asarray, (X, REL, Y))
    params = init_params(jax.random.PRNGKey(seed), d, R, codebook=codebook)
    if variant in ("oracle", "spectral"):
        if variant == "oracle":
            labels = villages if villages is not None else rng.integers(0, N_VILLAGES, size=V)
        else:
            labels = spectral_clusters(np.asarray(X), np.asarray(Y), N_VILLAGES, rng)
        params.pop("cb_q")
        params["cb_fixed"] = jax.nn.one_hot(jnp.asarray(labels), N_VILLAGES)
    P = n_params(params)
    opt = optax.adamw(lr, weight_decay=wd) if wd > 0 else optax.adam(lr)
    state = opt.init(params)

    def loss_fn(p):
        logits = forward(p, X, REL)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
        loss = ce.mean()
        if ent_w:
            _, a = name_embeddings(p)  # push code assignments toward one-hot (discrete latent)
            loss = loss + ent_w * (-(a * jnp.log(a + 1e-9)).sum(-1)).mean()
        return loss, (ce, logits)

    @jax.jit
    def step(p, s):
        (l, _), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    @jax.jit
    def evaluate(p):
        _, (ce, logits) = loss_fn(p)
        acc = (logits.argmax(-1) == Y).mean()
        # information about Y relative to a uniform prior over the 512 names, in bits
        info = jnp.sum(jnp.maximum(math.log2(V) - ce / math.log(2), 0.0))
        return acc, info, ce.mean() / math.log(2)

    t0 = time.time()
    first99 = None
    best = (0.0, 0.0, 99.0)
    for it in range(1, max_steps + 1):
        params, state, _ = step(params, state)
        if it % 50 == 0:
            acc, info, ce_bits = map(float, evaluate(params))
            best = max(best, (acc, info, ce_bits))
            if first99 is None and acc >= 0.99:
                first99 = it
            if acc == 1.0 and ce_bits < 0.05:
                break
    acc, info, ce_bits = best
    nmi = None
    if codebook and villages is not None and (variant.startswith("cb") or variant in ("oracle", "spectral")):
        _, a = name_embeddings(params)
        nmi = round(float(nmi_score(villages, np.asarray(a).argmax(-1))), 3)
    return dict(world=world, R=R, d=d, seed=seed, wd=wd, variant=variant, nmi=nmi, params=P, K_bits=K,
                n_facts=int(Y.shape[0]), acc=acc, info_bits=info, ce_bits=ce_bits,
                steps_to_99=first99, steps=it, secs=round(time.time() - t0, 1))


def nmi_score(u, v):
    """Normalised mutual information between two labelings (arithmetic-mean normalisation)."""
    cont = np.zeros((u.max() + 1, v.max() + 1))
    np.add.at(cont, (u, v), 1)
    pxy = cont / cont.sum(); px, py = pxy.sum(1), pxy.sum(0)
    nz = pxy > 0
    mi = (pxy[nz] * np.log(pxy[nz] / np.outer(px, py)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    return mi / max((h(px) + h(py)) / 2, 1e-12)


if __name__ == "__main__":
    world, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    ds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2, 3, 4, 6, 8, 12, 16, 24]
    seeds = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    wd = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    variant = sys.argv[7] if len(sys.argv) > 7 else "base"
    with open(out, "a") as f:
        for d in ds:
            for seed in range(seeds):
                res = run(world, R, d, seed, wd=wd, variant=variant)
                print(json.dumps(res), flush=True)
                f.write(json.dumps(res) + "\n")
