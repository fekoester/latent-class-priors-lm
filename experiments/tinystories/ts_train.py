"""TinyStories latent-prior experiment: train one small causal LM (resumable, early stopping on val loss).

Model: 2-layer pre-LN transformer, word-level V=4096, context T=128, tied embeddings.
Variants (exactly as in the toy world, codes enter as a fixed class embedding added to the word embedding,
used for input and tied output alike):  e_w = E[w] + C[class(w)]
  plain  : no class embedding
  spec   : classes clustered on this run's own training subset (unseen words share class K)
  oracle : classes clustered on the full TinyStories train set (~100x more text)
Final metrics on the held-out test stories with the best-val checkpoint, bucketed by the TRAIN count of the
input word w_t (the "entity") and, separately, of the target word w_{t+1}:
  nll   : next-token loss
  cmass : probability mass on the oracle class of the next word (the analogue of village mass)

Usage: python ts_train.py <variant> <d> <seed> <S (M train tokens)> <outdir>     (env DEADLINE, TSDATA)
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

T, B, LAYERS = 128, 64, 2
LR, WARM, WD = 2e-3, 200, 0.1
EVERY, PATIENCE = 250, int(os.environ.get("PATIENCE", 1500))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 6000))
SAVE_EVERY_SEC = 240
EDGES = [0, 1, 2, 4, 10, 32, 100, 1000, 10 ** 12]
BUCKETS = ["0", "1", "2-3", "4-9", "10-31", "32-99", "100-999", "1000+"]


def atomic_write(path, data, binary=False):
    tmp = path + ".tmp"
    with open(tmp, "wb" if binary else "w") as f:
        f.write(data)
    os.replace(tmp, path)


def init_params(key, V, d, n_cls):
    ks = iter(jax.random.split(key, 32))
    nrm = lambda shape, s: s * jax.random.normal(next(ks), shape)
    p = {"E": nrm((V, d), 0.5 / np.sqrt(d)), "P": nrm((T, d), 0.5 / np.sqrt(d)),
         "gf": jnp.ones(d), "bf": jnp.zeros(d), "layers": []}
    if n_cls:
        p["C"] = nrm((n_cls, d), 0.5 / np.sqrt(d))
    for _ in range(LAYERS):
        p["layers"].append({
            "g1": jnp.ones(d), "b1": jnp.zeros(d), "g2": jnp.ones(d), "b2": jnp.zeros(d),
            "Wqkv": nrm((d, 3 * d), 1 / np.sqrt(d)), "Wo": nrm((d, d), 1 / np.sqrt(d * 2 * LAYERS)),
            "W1": nrm((d, 4 * d), 1 / np.sqrt(d)), "c1": jnp.zeros(4 * d),
            "W2": nrm((4 * d, d), 1 / np.sqrt(4 * d * 2 * LAYERS)), "c2": jnp.zeros(d)})
    return p


def ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g + b


def make_forward(d, cls):
    H = max(1, d // 16)
    dh = d // H
    mask = jnp.tril(jnp.ones((T, T), bool))

    def forward(p, x):
        W = p["E"] + (p["C"][cls] if cls is not None else 0.0)
        h = W[x] + p["P"][: x.shape[1]]
        Tn = x.shape[1]
        for l in p["layers"]:
            a = ln(h, l["g1"], l["b1"]) @ l["Wqkv"]
            q, k, v = [z.reshape(z.shape[0], Tn, H, dh) for z in jnp.split(a, 3, -1)]
            att = jnp.einsum("bthd,bshd->bhts", q, k) / np.sqrt(dh)
            att = jnp.where(mask[:Tn, :Tn], att, -1e9)
            o = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(att, -1), v).reshape(h.shape)
            h = h + o @ l["Wo"]
            m = ln(h, l["g2"], l["b2"])
            h = h + jax.nn.gelu(m @ l["W1"] + l["c1"]) @ l["W2"] + l["c2"]
        return ln(h, p["gf"], p["bf"]) @ W.T

    return forward


def windows(arr):
    n = (len(arr) - 1) // T
    idx = np.arange(n)[:, None] * T + np.arange(T + 1)[None]
    return arr[idx]


def main(variant, d, seed, S, outdir):
    deadline = float(os.environ.get("DEADLINE", time.time() + 10 ** 9))
    run = f"{variant}_d{d}_S{S}_s{seed}"
    res_path, st_path, prog_path = f"{outdir}/res_{run}.json", f"{outdir}/state_{run}.pkl", f"{outdir}/prog_{run}.json"
    if os.path.exists(res_path) and os.path.exists(f"{outdir}/words_{run}.npz"):
        return
    if time.time() > deadline - 90:
        return
    D = np.load(os.environ.get("TSDATA", "tinystories/data/ts_prep.npz"))
    V, K = int(D["V"]), int(D["K"])
    train = jnp.asarray(D["train"][: S * 1_000_000].astype(np.int32))
    cnt = D[f"cnt_S{S}"]
    ocls = D["cls_oracle"].astype(np.int32)
    cls = {"plain": None, "oracle": ocls, "spec": D[f"cls_S{S}"].astype(np.int32)}[variant]
    cls_j = None if cls is None else jnp.asarray(cls)
    forward = make_forward(d, cls_j)
    valw = jnp.asarray(windows(D["val"].astype(np.int32))[:480])         # ~61k predicted tokens
    testw = windows(D["test"].astype(np.int32))

    def loss_fn(p, w):
        lp = jax.nn.log_softmax(forward(p, w[:, :-1]), -1)
        return -jnp.take_along_axis(lp, w[:, 1:, None], -1).mean()

    sched = optax.join_schedules([optax.linear_schedule(0.0, LR, WARM), optax.constant_schedule(LR)], [WARM])
    wd_mask = lambda p: jax.tree_util.tree_map(lambda x: x.ndim == 2, p)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=WD, mask=wd_mask))

    @jax.jit
    def train_chunk(p, o, key):
        def body(_, c):
            p, o, key, acc = c
            key, sk = jax.random.split(key)
            st = jax.random.randint(sk, (B,), 0, train.shape[0] - T - 1)
            w = train[st[:, None] + jnp.arange(T + 1)[None]]
            l, g = jax.value_and_grad(loss_fn)(p, w)
            u, o = opt.update(g, o, p)
            return optax.apply_updates(p, u), o, key, acc + l
        p, o, key, acc = jax.lax.fori_loop(0, 50, body, (p, o, key, 0.0))
        return p, o, key, acc / 50

    @jax.jit
    def val_loss(p):
        return jnp.mean(jnp.stack([loss_fn(p, valw[i:i + 60]) for i in range(0, 480, 60)]))

    @jax.jit
    def test_batch(p, w):
        lp = jax.nn.log_softmax(forward(p, w[:, :-1]), -1)
        nll = -jnp.take_along_axis(lp, w[:, 1:, None], -1)[..., 0]
        pc = jnp.exp(lp) @ jax.nn.one_hot(ocls, K + 1)                  # (B, T, K+1) mass per oracle class
        cm = jnp.take_along_axis(pc, jnp.asarray(ocls)[w[:, 1:]][..., None], -1)[..., 0]
        return nll, cm

    if os.path.exists(st_path):
        with open(st_path, "rb") as f:
            st = pickle.load(f)
        p, o = st["params"], st["opt"]
        key = st["key"]
    else:
        p = init_params(jax.random.PRNGKey(seed), V, d, (K + 1) if cls is not None else 0)
        o = opt.init(p)
        key = jax.random.PRNGKey(1000 + seed)
        st = dict(step=0, best_val=1e9, best_step=0, best_params=None, curve=[], secs=0.0, train_done=False)
    n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(p)))
    t_start = t_save = time.time()

    def save():
        st.update(params=jax.device_get(p), opt=jax.device_get(o), key=jax.device_get(key),
                  secs=st["secs"] + time.time() - t_start)
        atomic_write(st_path, pickle.dumps(st), binary=True)
        atomic_write(prog_path, json.dumps(dict(run=run, step=st["step"], best_val=st["best_val"],
                                                best_step=st["best_step"], curve=st["curve"])))

    while not st["train_done"]:
        p, o, key, tl = train_chunk(p, o, key)
        st["step"] += 50
        if st["step"] % EVERY == 0:
            vl = float(val_loss(p))
            st["curve"].append([st["step"], round(float(tl), 4), round(vl, 4)])
            if vl < st["best_val"]:
                st.update(best_val=vl, best_step=st["step"], best_params=jax.device_get(p))
            print(run, st["curve"][-1], flush=True)
            if st["step"] - st["best_step"] >= PATIENCE or st["step"] >= MAX_STEPS or not np.isfinite(vl):
                st["train_done"] = True
        now = time.time()
        if st["train_done"] or now - t_save > SAVE_EVERY_SEC or now > deadline - 25:
            save()  # adds the time since t_start to st["secs"]
            t_save = t_start = time.time()
            if now > deadline - 25 and not st["train_done"]:
                return
    if time.time() > deadline - 240:  # leave the test evaluation to the next chunk
        return
    t0 = time.time()
    bp = jax.tree_util.tree_map(jnp.asarray, st["best_params"])
    nll, cm = [], []
    for i in range(0, len(testw), B):
        a, b = test_batch(bp, jnp.asarray(testw[i:i + B]))
        nll.append(np.asarray(a))
        cm.append(np.asarray(b))
    nll, cm = np.concatenate(nll).ravel(), np.concatenate(cm).ravel()
    xin, yout = testw[:, :-1].ravel(), testw[:, 1:].ravel()
    out = dict(run=run, variant=variant, d=d, seed=seed, S=S, params=n_params, V=V, K=K,
               best_val=st["best_val"], best_step=st["best_step"], steps=st["step"], curve=st["curve"],
               secs=round(st["secs"] + time.time() - t_start, 1), test_secs=round(time.time() - t0, 1),
               test_nll=float(nll.mean()), test_cmass=float(cm.mean()), buckets=BUCKETS)
    for name, tok in (("by_input", xin), ("by_target", yout)):
        bk = np.searchsorted(EDGES, cnt[tok], side="right") - 1
        out[name] = [[int((bk == j).sum()), float(nll[bk == j].sum()), float((nll[bk == j] ** 2).sum()),
                      float(cm[bk == j].sum())] for j in range(len(BUCKETS))]
    # per-word test statistics (input word and target word), for word-level data-multiplier analysis
    words = {}
    for name, tok in (("in", xin), ("out", yout)):
        words[f"{name}_n"] = np.bincount(tok, minlength=V).astype(np.int32)
        words[f"{name}_nll"] = np.bincount(tok, weights=nll.astype(np.float64), minlength=V)
        words[f"{name}_nll2"] = np.bincount(tok, weights=nll.astype(np.float64) ** 2, minlength=V)
        words[f"{name}_cm"] = np.bincount(tok, weights=cm.astype(np.float64), minlength=V)
    tmp = f"{outdir}/words_{run}.tmp.npz"
    np.savez_compressed(tmp, **words)
    os.replace(tmp, f"{outdir}/words_{run}.npz")
    atomic_write(f"{outdir}/best_{run}.pkl", pickle.dumps(st["best_params"]), binary=True)  # for re-evaluation
    atomic_write(res_path, json.dumps(out))
    os.remove(st_path)
    print(run, "DONE", out["test_nll"], flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]), int(a[3]), a[4])
