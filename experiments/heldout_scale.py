"""Scaling study for held-out generalisation in the Zipf village world (resumable).

Same world, split and metrics as heldout.py, but long training with dense held-out curves, so that the
village-mass m(d, t) can be studied as a function of width d and steps t:
  mass : probability mass on x's true village for held-out in-village facts (Bayes 0.8, chance ~0.107)
  vll  : village log loss over all held-out facts, -log m for in-village facts and -log(1 - m) for noise
         facts (a proper score: an overconfident model cannot beat Bayes, H(0.8) = 0.500 nats)
Runs are resumable: state is checkpointed every few minutes and the run stops cleanly at DEADLINE
(unix time, env var), so it can be driven in chunks by a job runner with a wall-clock limit.

Usage: python heldout_scale.py <variant>[-lr<lr>][-F<n>] <d> <seed> <steps> <outdir>   (default lr 3e-3, F 1)
Writes <outdir>/res_<run>_T<steps>.json when done; <outdir>/prog_<run>.json (curve so far) and
<outdir>/state_<run>.pkl (parameters + optimiser state) are kept, so a later call with a larger <steps>
extends the same run instead of starting over.
"""
import json
import os
import pickle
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
EVERY, CHUNK = 250, 50
SNAPS = (1000, 2000, 4000, 8000, 16000, 32000, 64000)
SAVE_EVERY_SEC = 240
# curve columns; mass_noise / vll were added after the first chunk, so early rows of the first runs lack them
COLS = ["step", "train_acc", "train_loss", "mass", "hit", "nll", "mass_noise", "vll"]


def atomic_write(path, data, binary=False):
    tmp = path + ".tmp"
    with open(tmp, "wb" if binary else "w") as f:
        f.write(data)
    os.replace(tmp, path)


def main(variant, d, seed, steps, outdir, lr=3e-3):
    kind, *opts = variant.split("-")  # options: lr<lr> (learning-rate sweep), F<n> (n x facts per name)
    F = 1
    for o in opts:
        if o.startswith("lr"):
            lr = float(o[2:])
        elif o.startswith("F"):
            F = int(o[1:])
        else:
            raise ValueError(variant)
    run_tag = f"{variant}_d{d}_s{seed}"  # state is shared by all step budgets: a longer run extends a shorter one
    res_path = f"{outdir}/res_{run_tag}_T{steps}.json"
    st_path, prog_path = f"{outdir}/state_{run_tag}.pkl", f"{outdir}/prog_{run_tag}.json"
    if os.path.exists(res_path):
        return
    deadline = float(os.environ.get("DEADLINE", "inf"))
    if time.time() > deadline - 90:  # not worth starting a chunk this close to the wall-clock limit
        return

    rng = np.random.default_rng(5000 + seed)
    Xn, RELn, Yn, noise, village_of = zw.make_zipf_world(rng, F)
    test = np.random.default_rng(9000 + seed).random(len(Xn)) < HOLD
    tr, te_in, te_nz = ~test, test & ~noise, test & noise
    crng = np.random.default_rng(seed)
    if kind == "spec":
        labels = tw.spectral_clusters(Xn[tr], Yn[tr], C, crng)
    elif kind == "bethe":
        labels, _ = sd.cluster(sd.adjacency(Xn[tr], Yn[tr]), "bethe_rec", C, crng)
    elif kind == "oracle":
        labels = village_of
    else:
        labels = None
    k = int(labels.max() + 1) if labels is not None else 0

    params = tw.init_params(jax.random.PRNGKey(seed), d, zw.R_MAX * F, codebook=k)
    if labels is not None:
        params.pop("cb_q")
        params["cb_fixed"] = jax.nn.one_hot(jnp.asarray(labels), k)
    P = tw.n_params(params)
    wd = 0.1 if kind == "base_wd" else 0.0
    opt = optax.adamw(lr, weight_decay=wd) if wd else optax.adam(lr)
    state = opt.init(params)

    Xt, Rt, Yt = map(jnp.asarray, (Xn[tr], RELn[tr], Yn[tr]))
    Xe, Re, Ye = map(jnp.asarray, (Xn[te_in], RELn[te_in], Yn[te_in]))
    vmask = jnp.asarray(village_of[Xn[te_in]][:, None] == village_of[None, :])
    Xz, Rz = map(jnp.asarray, (Xn[te_nz], RELn[te_nz]))  # held-out noise facts (target outside the village)
    vmask_z = jnp.asarray(village_of[Xn[te_nz]][:, None] == village_of[None, :])
    vt = village_of[Xn[te_in]]
    sizes = np.bincount(village_of, minlength=C)

    def loss_fn(p):
        return optax.softmax_cross_entropy_with_integer_labels(tw.forward(p, Xt, Rt), Yt).mean()

    def body(_, ps):
        p, s = ps
        g = jax.grad(loss_fn)(p)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s

    @jax.jit
    def multi_step(p, s):
        return jax.lax.fori_loop(0, CHUNK, body, (p, s))

    @jax.jit
    def evaluate(p):
        tl = tw.forward(p, Xt, Rt)
        tr_acc = (tl.argmax(-1) == Yt).mean()
        tr_loss = optax.softmax_cross_entropy_with_integer_labels(tl, Yt).mean()
        logp = jax.nn.log_softmax(tw.forward(p, Xe, Re), -1)
        mass = jnp.where(vmask, jnp.exp(logp), 0.0).sum(-1)
        hit = jnp.take_along_axis(vmask, logp.argmax(-1)[:, None], 1)[:, 0]
        nll = -jnp.take_along_axis(logp, Ye[:, None], 1)[:, 0]
        mz = jnp.where(vmask_z, jnp.exp(jax.nn.log_softmax(tw.forward(p, Xz, Rz), -1)), 0.0).sum(-1)
        # village log loss over all held-out facts: a proper score for "is y in x's village?" (Bayes: H(0.8))
        vll = jnp.concatenate([-jnp.log(jnp.clip(mass, 1e-6, 1)), -jnp.log(jnp.clip(1 - mz, 1e-6, 1))]).mean()
        return tr_acc, tr_loss, mass, hit, nll, mz, vll

    it, curve, snaps, secs = 0, [], {}, 0.0
    if os.path.exists(st_path):
        with open(st_path, "rb") as f:
            st = pickle.load(f)
        if st["it"] > steps:
            raise RuntimeError(f"state {st_path} is already past {steps} steps")
        params = jax.tree_util.tree_map(jnp.asarray, st["params"])
        state = jax.tree_util.tree_map(jnp.asarray, st["state"])
        it, curve, snaps, secs = st["it"], st["curve"], st["snaps"], st["secs"]

    def save():
        st = dict(params=jax.device_get(params), state=jax.device_get(state), it=it, curve=curve,
                  snaps=snaps, secs=secs)
        atomic_write(st_path, pickle.dumps(st), binary=True)
        atomic_write(prog_path, json.dumps(dict(variant=variant, d=d, seed=seed, T=steps, it=it, curve=curve)))

    t_start = t_save = time.time()
    while it < steps:
        params, state = multi_step(params, state)
        it += CHUNK
        if it % EVERY == 0:
            a, l, mass, hit, nll, mz, vll = (np.asarray(x) for x in evaluate(params))
            curve.append([it, round(float(a), 4), round(float(l), 4), round(float(mass.mean()), 4),
                          round(float(hit.mean()), 4), round(float(nll.mean()), 3),
                          round(float(mz.mean()), 4), round(float(vll), 4)])
            if it in SNAPS:
                snaps[it] = [[int((vt == v).sum()), float(mass[vt == v].sum()), float(hit[vt == v].sum())]
                             for v in range(C)]
        now = time.time()
        if it < steps and (now > deadline - 25 or now - t_save > SAVE_EVERY_SEC):
            secs += now - t_start
            t_start = t_save = now
            save()
            if now > deadline - 25:
                return
    secs += time.time() - t_start
    res = dict(variant=variant, d=d, seed=seed, T=steps, params=P, k=k, lr=lr, F=F,
               nmi=None if labels is None else round(float(tw.nmi_score(village_of, labels)), 3),
               n_train=int(tr.sum()), n_test_in=int(te_in.sum()), n_test_noise=int(te_nz.sum()),
               chance_mass=float(np.mean(sizes[vt] / V)),
               bayes_nll=float(np.mean(-np.log((1 - EPS) / sizes[vt]))),
               sizes=sizes.tolist(), secs=round(secs, 1),
               curve_cols=COLS, curve=curve,
               snaps={str(s): v for s, v in snaps.items()})
    save()  # keep the final state so that a longer budget can continue from here
    atomic_write(res_path, json.dumps(res))


if __name__ == "__main__":
    v, d, s, T, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    os.makedirs(out, exist_ok=True)
    main(v, d, s, T, out)
