"""Held-out generalisation in the Zipf village world: does a latent village code let the model predict
facts it has never seen?

Setup: the Zipf world of zipfworld.py. 20% of the facts are held out. A held-out fact (x, r, y) with y in
x's village is unpredictable as an individual fact, but its *village* is predictable: the Bayes predictor
that knows the villages puts mass 1 - eps = 0.8 on x's village, uniform inside it. A pure memoriser puts
mass ~ size/512 there (chance).

Metrics on held-out in-village facts (per checkpoint):
  mass : softmax probability mass the model puts on x's true village       (Bayes 0.8, chance size/512)
  hit  : argmax lands in x's village                                        (chance size/512)
  nll  : -log p(y) in nats, vs Bayes -log(0.8/size) and chance log(512)
Clusterings (spec, bethe) are computed on the training facts only.

Variants: base, base_wd (AdamW 0.1), spec (fixed codes: normalised-adjacency spectral, k=32),
bethe (fixed codes: recursive Bethe Hessian, k estimated), oracle (fixed codes = true villages).

Usage: python heldout.py <variant> <out.jsonl> <d1,d2,...> <seed0,seed1,...>
"""
import json
import math
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import spectral_diag as sd
import toyworld as tw
import zipfworld as zw

V, C, EPS = zw.V, zw.C, zw.EPS
HOLD = 0.2
STEPS, EVERY = 4000, 200


def run(variant, d, seed, lr=3e-3):
    rng = np.random.default_rng(5000 + seed)
    Xn, RELn, Yn, noise, village_of = zw.make_zipf_world(rng)
    test = np.random.default_rng(9000 + seed).random(len(Xn)) < HOLD
    tr = ~test
    te_in = test & ~noise  # held-out facts whose target is in x's village

    crng = np.random.default_rng(seed)
    if variant == "spec":
        labels = tw.spectral_clusters(Xn[tr], Yn[tr], C, crng)
    elif variant == "bethe":
        labels, _ = sd.cluster(sd.adjacency(Xn[tr], Yn[tr]), "bethe_rec", C, crng)
    elif variant == "oracle":
        labels = village_of
    else:
        labels = None
    k = int(labels.max() + 1) if labels is not None else 0

    params = tw.init_params(jax.random.PRNGKey(seed), d, zw.R_MAX, codebook=k)
    if labels is not None:
        params.pop("cb_q")
        params["cb_fixed"] = jax.nn.one_hot(jnp.asarray(labels), k)
    P = tw.n_params(params)
    wd = 0.1 if variant == "base_wd" else 0.0
    opt = optax.adamw(lr, weight_decay=wd) if wd else optax.adam(lr)
    state = opt.init(params)

    Xt, Rt, Yt = map(jnp.asarray, (Xn[tr], RELn[tr], Yn[tr]))
    Xe, Re, Ye = map(jnp.asarray, (Xn[te_in], RELn[te_in], Yn[te_in]))
    vmask = jnp.asarray(village_of[Xn[te_in]][:, None] == village_of[None, :])  # (n_test, V)
    size_te = np.bincount(village_of, minlength=C)[village_of[Xn[te_in]]]
    bayes_nll = float(np.mean(-np.log((1 - EPS) / size_te)))

    def loss_fn(p):
        return optax.softmax_cross_entropy_with_integer_labels(tw.forward(p, Xt, Rt), Yt).mean()

    @jax.jit
    def step(p, s):
        g = jax.grad(loss_fn)(p)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s

    @jax.jit
    def evaluate(p):
        tr_acc = (tw.forward(p, Xt, Rt).argmax(-1) == Yt).mean()
        logp = jax.nn.log_softmax(tw.forward(p, Xe, Re), -1)
        mass = jnp.where(vmask, jnp.exp(logp), 0.0).sum(-1)
        hit = jnp.take_along_axis(vmask, logp.argmax(-1)[:, None], 1)[:, 0]
        nll = -jnp.take_along_axis(logp, Ye[:, None], 1)[:, 0]
        return tr_acc, mass, hit, nll

    t0 = time.time()
    curve, per_fact = [], {}
    for it in range(1, STEPS + 1):
        params, state = step(params, state)
        if it % EVERY == 0:
            a, mass, hit, nll = (np.asarray(x) for x in evaluate(params))
            curve.append(dict(step=it, train_acc=float(a), mass=float(mass.mean()),
                              hit=float(hit.mean()), nll=float(nll.mean())))
            per_fact[it] = (mass, hit)
    best = max(curve, key=lambda c: c["mass"])["step"]
    vt = village_of[Xn[te_in]]
    villages = []
    for v in range(C):
        m = vt == v
        villages.append(dict(v=v, size=int((village_of == v).sum()), n_test=int(m.sum()),
                             mass_end=float(per_fact[STEPS][0][m].sum()), hit_end=float(per_fact[STEPS][1][m].sum()),
                             mass_best=float(per_fact[best][0][m].sum()), hit_best=float(per_fact[best][1][m].sum())))
    return dict(variant=variant, d=d, seed=seed, params=P, k=k,
                nmi=None if labels is None else round(float(tw.nmi_score(village_of, labels)), 3),
                n_train=int(tr.sum()), n_test_in=int(te_in.sum()),
                chance_mass=float(np.mean(size_te / V)), bayes_nll=bayes_nll, chance_nll=math.log(V),
                best_step=best, secs=round(time.time() - t0, 1), curve=curve, villages=villages)


if __name__ == "__main__":
    variant, out = sys.argv[1], sys.argv[2]
    ds = [int(x) for x in sys.argv[3].split(",")]
    seeds = [int(x) for x in sys.argv[4].split(",")]
    with open(out, "a") as f:
        for d in ds:
            for s in seeds:
                res = run(variant, d, s)
                end = res["curve"][-1]
                print(json.dumps(dict(variant=variant, d=d, seed=s, k=res["k"], nmi=res["nmi"],
                                      train_acc=end["train_acc"], mass_end=round(end["mass"], 3),
                                      mass_best=round(max(c["mass"] for c in res["curve"]), 3),
                                      chance=round(res["chance_mass"], 3), secs=res["secs"])), flush=True)
                f.write(json.dumps(res) + "\n")
                f.flush()
