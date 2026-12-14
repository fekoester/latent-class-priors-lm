"""Stage 0, part 3: decompose GPT-2 small's FineWeb val loss by word training-count and pieces-per-word, and transfer
the toy's per-bucket relative gains to a predicted delta-loss for a speedrun-sized run.

Words: maximal runs of GPT-2 tokens whose text starts with a letter; a token continues the current word if it has no
leading space and the previous token ended in a letter. The first token's leading space is dropped from the word key
(" the" and "the" are one word). Non-word tokens (punctuation, digits, whitespace, EOT) are counted separately.
Training counts come from one 100M-token train shard, scaled to a training budget of D tokens.
usage: python stage0_words.py <data_dir> <nll.npy> <tok.npy> <toygain.json> > stage0_report.txt
"""
import json, sys
import numpy as np

data, nllf, tokf, tgf = sys.argv[1:5]
vocab = json.load(open(f"{data}/vocab.json"))
V = 50257
s_of = [None] * V
for s, i in vocab.items():
    s_of[i] = s
sp = np.array([s.startswith("Ġ") for s in s_of])
body = [s[1:] if s.startswith("Ġ") else s for s in s_of]
first_a = np.array([b[:1].isalpha() for b in body])
last_a = np.array([b[-1:].isalpha() for b in body])
canon = np.arange(V)
for i in range(V):
    if sp[i] and body[i] in vocab:
        canon[i] = vocab[body[i]]


def words(tok):
    """returns per-token word index (-1 for non-word tokens), word start positions, word lengths, word hash keys"""
    wt = first_a[tok]
    cont = np.zeros(len(tok), bool)
    cont[1:] = wt[1:] & ~sp[tok[1:]] & wt[:-1] & last_a[tok[:-1]]
    start = wt & ~cont
    wid = np.where(wt, np.cumsum(start) - 1, -1)
    st = np.nonzero(start)[0]
    ln = np.bincount(wid[wt], minlength=len(st))
    h = np.zeros(len(st), np.uint64)
    pos = np.nonzero(wt)[0]
    j = pos - st[wid[pos]]
    c = canon[tok].astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        for k in range(int(j.max()) + 1):
            sel = pos[j == k]
            h[wid[sel]] = h[wid[sel]] * np.uint64(1000003) + c[sel]
    return wid, st, ln, h


def shard(f):
    return np.fromfile(f, dtype=np.uint16, offset=1024).astype(np.int64)


tr = shard(f"{data}/fineweb_train_000001.bin")
_, _, _, htr = words(tr)
uk, uc = np.unique(htr, return_counts=True)
print(f"train shard: {len(tr)} tokens, {len(htr)} words, {len(uk)} word types, {len(tr)/len(htr):.3f} tokens/word")
rank = np.empty(len(uk), np.int64); rank[np.argsort(-uc, kind="stable")] = np.arange(len(uk))

nll = np.load(nllf); tok = np.load(tokf).astype(np.int64)
wid, st, ln, h = words(tok)
ok = np.isfinite(nll)
wnll = np.bincount(wid[(wid >= 0) & ok], weights=nll[(wid >= 0) & ok], minlength=len(st))
wfull = np.bincount(wid[(wid >= 0) & ok], minlength=len(st)) == ln          # all pieces of the word scored
idx = np.searchsorted(uk, h); idx = np.minimum(idx, len(uk) - 1)
known = uk[idx] == h
c100 = np.where(known, uc[idx], 0)
rk = np.where(known, rank[idx], 10 ** 9)
tot = nll[ok].sum(); ntok = ok.sum()
nonword = nll[ok & (wid < 0)].sum()
print(f"val: {ntok} scored tokens, mean nll {tot/ntok:.4f}; word tokens carry {(tot-nonword)/tot:.1%} of the loss, "
      f"non-word tokens {nonword/tot:.1%} ({(ok & (wid < 0)).sum()/ntok:.1%} of tokens)")
W = wfull
multi = ln >= 2
print(f"val words: {W.sum()}, multi-token {multi[W].mean():.1%} of words, carrying {wnll[W & multi].sum()/tot:.1%} of total loss; "
      f"single-token words {wnll[W & ~multi].sum()/tot:.1%}")
for V_cls in (4096, 16384, 65536):
    cov = W & (rk < V_cls)
    print(f"  class vocabulary = top {V_cls:>5} words: covers {cov.sum()/W.sum():.1%} of word occurrences, "
          f"{wnll[cov].sum()/tot:.1%} of total loss; multi-token words covered: {wnll[cov & multi].sum()/tot:.1%} of loss")

TG = json.load(open(tgf))
EDGES = [0, 1, 2, 4, 10, 32, 100, 1000, 10 ** 12]
names = TG["buckets"]
print("\nloss share by training count of the word at budget D (count = shard count x D/100M) [single | multi], % of total loss")
res = {}
for D in (0.33e9, 1.57e9):
    cD = c100 * D / 1e8
    b = np.digitize(cD, EDGES[1:-1])
    share = np.zeros((8, 2))
    np.add.at(share, (b[W], multi[W].astype(int)), wnll[W])
    share /= tot
    res[D] = share
    print(f" D = {D/1e9:.2f}B tokens")
    for i, nm in enumerate(names):
        print(f"   {nm:>8}: {100*share[i,0]:6.2f} | {100*share[i,1]:6.2f}")


def predict(share, g, only_multi=False, cov_mask_share=None):
    g = np.nan_to_num(np.array(g), nan=0.0)
    gg = g.copy()
    if only_multi:
        gg[:, 0] = 0
    return (share * gg).sum()                        # fraction of total loss removed


print("\npredicted delta loss (nats/token) at mean loss %.3f, by toy model and transfer rule:" % (tot / ntok))
for D, share in res.items():
    for k in ("in_d64", "in_d128", "in_d512", "both_d512"):
        f_all = predict(share, TG[k]["g"])
        f_mul = predict(share, TG[k]["g"], only_multi=True)
        print(f"  D={D/1e9:.2f}B  {k:9}: all words {f_all*tot/ntok:.4f} ({100*f_all:.2f}% of loss)   "
              f"multi-token words only {f_mul*tot/ntok:.4f} ({100*f_mul:.2f}%)")
