"""Rare-unit mass vs data size, FineWeb vs TinyStories, both in GPT-2 tokens (CPU only).
TinyStories is tokenized here with a plain-Python GPT-2 byte-level BPE (vocab.json + merges.txt, cached per pre-token).
For D in 1M..100M: share of positions whose unigram / bigram / trigram was seen < 10 (and < 100) times in the first D
tokens, and the number of distinct bigrams. usage: python3 tail_compare.py <stage0 data dir> <TinyStories train txt>
"""
import json, sys, time
import numpy as np
import regex

data, ts_txt = sys.argv[1], sys.argv[2]
NMAX, VP = 10 ** 8, 50304


def gpt2_encoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    b2u = dict(zip(bs, map(chr, cs)))
    vocab = json.load(open(f"{data}/vocab.json"))
    ranks = {tuple(l.split()): i for i, l in enumerate(open(f"{data}/merges.txt", encoding="utf-8").read().split("\n")[1:]) if l}
    pat = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    cache = {}

    def bpe(tok):
        word = tuple(tok)
        while len(word) > 1:
            pairs = [(ranks.get((word[i], word[i + 1]), 1 << 30), i) for i in range(len(word) - 1)]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            a, b = word[i], word[i + 1]
            out, j = [], 0
            while j < len(word):
                if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                    out.append(a + b); j += 2
                else:
                    out.append(word[j]); j += 1
            word = tuple(out)
        return [vocab[w] for w in word]

    def encode(text):
        ids = []
        for pt in pat.findall(text):
            e = cache.get(pt)
            if e is None:
                e = cache[pt] = bpe("".join(b2u[b] for b in pt.encode("utf-8")))
            ids.extend(e)
        return ids
    return encode


def stats(name, t):
    print(f"{name}: D | unigram pos.<10x <100x | bigram types | bigram pos.<10x <100x | trigram pos.<10x <100x", flush=True)
    for D in (10 ** 6, 3 * 10 ** 6, 10 ** 7, 3 * 10 ** 7, 10 ** 8):
        x = t[:D]
        c1 = np.bincount(x, minlength=VP)[x]
        k2 = x[:-1] * VP + x[1:]
        u, inv, c = np.unique(k2, return_inverse=True, return_counts=True); n2 = c[inv]
        k3 = (x[:-2] * VP + x[1:-1]) * VP + x[2:]
        _, inv3, c3 = np.unique(k3, return_inverse=True, return_counts=True); n3 = c3[inv3]
        print(f"  {D:7.0e} | {(c1 < 10).mean():6.1%} {(c1 < 100).mean():6.1%} | {len(u) / 1e6:6.2f}M | "
              f"{(n2 < 10).mean():6.1%} {(n2 < 100).mean():6.1%} | {(n3 < 10).mean():6.1%} {(n3 < 100).mean():6.1%}", flush=True)


t0 = time.time()
enc = gpt2_encoder()
ids = []
with open(ts_txt, encoding="utf-8") as f:
    buf = ""
    while len(ids) < NMAX:
        chunk = f.read(8 << 20)
        if not chunk:
            break
        buf += chunk
        stories = buf.split("<|endoftext|>")
        buf = stories.pop()
        for s in stories:
            ids.extend(enc(s.strip()))
            ids.append(50256)
ts = np.asarray(ids[:NMAX], dtype=np.int64)
print(f"TinyStories: {len(ts) / 1e6:.0f}M GPT-2 tokens, {len(np.unique(ts))} token types, tokenized in {time.time() - t0:.0f}s", flush=True)
stats("TinyStories (GPT-2 tokens)", ts)
fw = np.fromfile(f"{data}/fineweb_train_000001.bin", dtype=np.uint16, offset=1024).astype(np.int64)[:NMAX]
stats("FineWeb (GPT-2 tokens)", fw)
