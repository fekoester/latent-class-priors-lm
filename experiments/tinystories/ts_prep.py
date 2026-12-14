"""TinyStories version of the latent-prior experiment: data preparation.

Toy world -> real text:
  name x               -> word type w
  facts about x        -> the contexts w occurs in (train count of w = "facts per entity", Zipf)
  village              -> word class
  oracle codes         -> classes from PPMI-SVD + k-means on the FULL TinyStories train set (~100x more text)
  spectral codes       -> the same clustering, but computed on the model's own training subset only
  held-out facts       -> held-out stories (the official valid file)
A class bigram model p(w'|w) = p(c'|c) p(w'|c') is a degree-corrected SBM on the bigram graph, so the
classes play exactly the role of the villages.

Writes <out>.npz with
  train  : token ids of the shuffled train stories, first MAX_TRAIN tokens (subsets S = prefixes)
  val    : 0.5M tokens (early stopping), test : up to 4M tokens (final metrics), both from the valid file
  cls_oracle, cls_S<S> : class of each word, K = unseen-in-subset; cnt_S<S> : train counts per subset
Usage: python ts_prep.py <data_dir> <out.npz>
"""
import collections
import multiprocessing as mp
import re
import sys
import time

import numpy as np

V, K = 4096, 64
SUBSETS = (1, 4, 16)          # training-subset sizes, millions of tokens
MAX_TRAIN = max(SUBSETS) * 1_000_000
N_VAL, N_TEST = 500_000, 4_000_000
RANK = 100
TOK = re.compile(r"[a-z]+(?:'[a-z]+)*|[0-9]+|[^\sa-z0-9]")
SPECIALS = ["<unk>", "<eos>"]


def stories(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [s.strip() for s in text.split("<|endoftext|>") if s.strip()]


def count_chunk(chunk):
    c = collections.Counter()
    for s in chunk:
        c.update(TOK.findall(s.lower()))
    return c


_VOC = None


def _init(voc):
    global _VOC
    _VOC = voc


def ids_chunk(chunk):
    out = []
    for s in chunk:
        out.extend(_VOC.get(t, 0) for t in TOK.findall(s.lower()))
        out.append(1)  # <eos>
    return np.array(out, dtype=np.uint16)


def chunks(xs, n):
    step = (len(xs) + n - 1) // n
    return [xs[i:i + step] for i in range(0, len(xs), step)]


def bigram_counts(ids):
    B = np.zeros(V * V, dtype=np.int64)
    for i in range(0, len(ids) - 1, 50_000_000):
        a = ids[i:i + 50_000_001].astype(np.int64)
        B += np.bincount(a[:-1] * V + a[1:], minlength=V * V)
    return B.reshape(V, V)


def ppmi(M, alpha=0.75):
    M = M.astype(np.float64)
    N = M.sum()
    rw = M.sum(1, keepdims=True)
    cc = M.sum(0) ** alpha
    pc = cc / cc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(M / (rw * pc[None, :]))   # log p(w,c) / (p(w) p_alpha(c))
    pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(pmi, 0.0)


def kmeans(X, k, rng, iters=60, restarts=6):
    best = None
    for _ in range(restarts):
        cen = [X[rng.integers(len(X))]]
        for _ in range(k - 1):  # k-means++
            d2 = np.min(((X[:, None, :] - np.array(cen)[None]) ** 2).sum(-1), 1)
            cen.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        cen = np.array(cen)
        for _ in range(iters):
            lab = np.argmin(((X ** 2).sum(1)[:, None] - 2 * X @ cen.T + (cen ** 2).sum(1)[None]), 1)
            new = np.array([X[lab == j].mean(0) if np.any(lab == j) else cen[j] for j in range(k)])
            if np.allclose(new, cen):
                break
            cen = new
        inertia = ((X - cen[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    return best[1]


def classes(B, rng):
    """PPMI of right and left contexts -> rank-RANK spectral embedding -> k-means. Unseen words -> class K."""
    seen = (B.sum(1) + B.sum(0)) > 0
    F = np.concatenate([ppmi(B), ppmi(B.T)], 1)[seen]
    lam, U = np.linalg.eigh(F @ F.T)
    lam, U = lam[::-1][:RANK], U[:, ::-1][:, :RANK]
    X = U * np.sqrt(np.maximum(lam, 0))[None]
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    lab = np.full(V, K, dtype=np.int16)
    lab[seen] = kmeans(X, K, rng)
    return lab


def nmi(a, b):
    ct = collections.Counter(zip(a.tolist(), b.tolist()))
    n = len(a)
    pa, pb = collections.Counter(a.tolist()), collections.Counter(b.tolist())
    I = sum(c / n * np.log(c * n / (pa[i] * pb[j])) for (i, j), c in ct.items())
    H = lambda p: -sum(c / n * np.log(c / n) for c in p.values())
    return I / np.sqrt(H(pa) * H(pb))


def main(data_dir, out):
    t0 = time.time()
    rng = np.random.default_rng(0)
    tr = stories(f"{data_dir}/TinyStoriesV2-GPT4-train.txt")
    va = stories(f"{data_dir}/TinyStoriesV2-GPT4-valid.txt")
    order = rng.permutation(len(tr))
    tr = [tr[i] for i in order]
    print(f"{len(tr)} train / {len(va)} valid stories, {time.time() - t0:.0f}s", flush=True)
    with mp.Pool(12) as pool:
        cnt = collections.Counter()
        for c in pool.map(count_chunk, chunks(tr, 96)):
            cnt.update(c)
    words = [w for w, _ in cnt.most_common(V - len(SPECIALS))]
    vocab = {w: i for i, w in enumerate(SPECIALS + words)}
    cov = sum(cnt[w] for w in words) / sum(cnt.values())
    print(f"vocab {V}: covers {cov:.4f} of train tokens, {time.time() - t0:.0f}s", flush=True)
    with mp.Pool(12, initializer=_init, initargs=(vocab,)) as pool:
        full = np.concatenate(pool.map(ids_chunk, chunks(tr, 96)))
        vids = np.concatenate(pool.map(ids_chunk, chunks(va, 12)))
    print(f"train tokens {len(full)}, valid tokens {len(vids)}, {time.time() - t0:.0f}s", flush=True)
    res = dict(V=V, K=K, train=full[:MAX_TRAIN], val=vids[:N_VAL], test=vids[N_VAL:N_VAL + N_TEST],
               vocab=np.array(SPECIALS + words), n_full=len(full))
    res["cls_oracle"] = classes(bigram_counts(full), rng)
    res["cnt_full"] = np.bincount(full, minlength=V)
    print(f"oracle classes done, {time.time() - t0:.0f}s", flush=True)
    for S in SUBSETS:
        sub = full[:S * 1_000_000]
        res[f"cnt_S{S}"] = np.bincount(sub, minlength=V)
        res[f"cls_S{S}"] = classes(bigram_counts(sub), rng)
        m = res[f"cls_S{S}"] < K
        print(f"S={S}M: {m.sum()} words seen, NMI vs oracle (seen words) "
              f"{nmi(res[f'cls_S{S}'][m], res['cls_oracle'][m]):.3f}, {time.time() - t0:.0f}s", flush=True)
    np.savez(out, **res)
    vo = res["vocab"]
    for j in range(K):
        mem = np.where(res["cls_oracle"] == j)[0]
        top = mem[np.argsort(-res["cnt_full"][mem])][:12]
        print(f"class {j:2d} ({len(mem):4d}): {' '.join(vo[top])}")
    print(f"PREP_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
