"""FineWeb (modded-nanogpt GPT-2 token shards) prep for the class-prior test in the variance-dominated regime.

From the first NTR training tokens (training data only):
  cls   : token classes. Context vector of a token = its right (next-token) and left (previous-token) counts over the
          NC most frequent tokens -> PPMI -> rank-128 SVD -> unit norm -> k-means (K classes, weighted by log count).
          Tokens seen < MINC times get class K ("none"), as do tokens never seen.
  cnt   : unigram counts (for bucketed evaluation by target-token frequency)
  bk/bc : sorted unique bigram keys prev * 50304 + cur and their counts (bucketed evaluation by input-bigram frequency)
usage: python fw_prep.py <data_dir> <n_train_tokens> <K> <out.npz>
"""
import json, sys, time
import numpy as np
from scipy.sparse import coo_matrix, hstack
from scipy.sparse.linalg import svds
from sklearn.cluster import MiniBatchKMeans

data, NTR, K, out = sys.argv[1], int(float(sys.argv[2])), int(sys.argv[3]), sys.argv[4]
V, VP, NC, MINC = 50257, 50304, 2000, 5
t0 = time.time()


def shard(path, n):
    hdr = np.fromfile(path, dtype=np.int32, count=256)
    assert hdr[0] == 20240520, f"bad shard header in {path}"
    return np.fromfile(path, dtype=np.uint16, count=min(n, int(hdr[2])), offset=256 * 4)


toks, have, i = [], 0, 1
while have < NTR:
    t = shard(f"{data}/fineweb_train_{i:06d}.bin", NTR - have)
    toks.append(t); have += len(t); i += 1
tok = np.concatenate(toks).astype(np.int64)
cnt = np.bincount(tok, minlength=VP)
print(f"{len(tok) / 1e6:.0f}M tokens, {int((cnt > 0).sum())} token types seen, {time.time() - t0:.0f}s", flush=True)

# bigram counts for bucketed evaluation
key = tok[:-1] * VP + tok[1:]
bk, bc = np.unique(key, return_counts=True)
del key
print(f"{len(bk) / 1e6:.1f}M distinct bigrams; seen once: {np.mean(bc == 1):.0%} of bigram types, "
      f"{bc[bc == 1].sum() / bc.sum():.1%} of positions; <10x: {bc[bc < 10].sum() / bc.sum():.1%} of positions", flush=True)

# distributional token classes
top = np.argsort(-cnt)[:NC]
ci = np.full(VP, -1); ci[top] = np.arange(NC)
a, b = tok[:-1], tok[1:]
m = ci[b] >= 0
Rm = coo_matrix((np.ones(int(m.sum()), np.float32), (a[m], ci[b[m]])), shape=(VP, NC)).tocsr()
m = ci[a] >= 0
Lm = coo_matrix((np.ones(int(m.sum()), np.float32), (b[m], ci[a[m]])), shape=(VP, NC)).tocsr()
del a, b, m
M = hstack([Rm, Lm]).tocoo()
tot = M.data.sum()
rs = np.bincount(M.row, weights=M.data, minlength=VP)
cs = np.bincount(M.col, weights=M.data, minlength=2 * NC)
pmi = np.log(M.data * tot / (rs[M.row] * cs[M.col]))
keep = pmi > 0
P = coo_matrix((pmi[keep].astype(np.float32), (M.row[keep], M.col[keep])), shape=M.shape).tocsr()
U, S, _ = svds(P, k=128)
X = U * np.sqrt(S)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
seen = cnt >= MINC
km = MiniBatchKMeans(K, random_state=0, batch_size=8192, n_init=3).fit(X[seen], sample_weight=np.log1p(cnt[seen]))
cls = np.full(VP, K, dtype=np.int32)
cls[seen] = km.labels_
print(f"classes: {int(seen.sum())} tokens with >= {MINC} counts in {K} classes; {time.time() - t0:.0f}s", flush=True)

# show a few classes (most frequent members) as a sanity check
try:
    vocab = json.load(open(f"{data}/vocab.json"))
    inv = {v: k.replace("Ġ", "_") for k, v in vocab.items()}
    mass = np.bincount(cls, weights=cnt, minlength=K + 1)[:K]
    for k in np.argsort(-mass)[:: max(1, K // 12)][:12]:
        mem = np.where(cls == k)[0]
        mem = mem[np.argsort(-cnt[mem])][:12]
        print(f"  class {k:3d} ({int((cls == k).sum())} tokens): " + " ".join(inv.get(int(t), "?") for t in mem))
except FileNotFoundError:
    pass
np.savez_compressed(out, cls=cls, cnt=cnt, bk=bk, bc=bc.astype(np.int32), K=K, NTR=len(tok))
print("saved", out, f"{time.time() - t0:.0f}s")
