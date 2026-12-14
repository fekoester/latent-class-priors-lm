"""Bridge experiment, data: the SAME word streams as ts_prep.py, re-tokenized into BPE sub-word pieces.

Every word of the V=4096 vocabulary is split into pieces by a byte-pair encoding learned on the word frequencies
(full corpus counts), SentencePiece style: the first piece of a word carries a word-start marker "_". With a piece
vocabulary of NT tokens, frequent words stay single tokens and rare words become multi-token, as in real BPE LMs.
The units of the latent prior stay the words, with the same classes and the same training counts as before, so the
data-multiplier k can be compared with the word-level result directly.

Per token we store
  tok  : piece id
  wid  : id of the word the piece belongs to (the "unit")
  pref : id of the dictionary word spelled by the pieces from the start of the current word up to and including
         this piece, or -1. Causal: it uses only the pieces seen so far ("longest dictionary word ending here",
         restricted to the current word). For "playing" = [_play, ing] it is "play" at _play and "playing" at ing.
  occ  : running index of the word occurrence (to sum piece losses into word losses)

  python bpe_prep.py <ts_prep.npz> <out.npz> [NT=1024]
"""
import sys
import time
from collections import Counter

import numpy as np


def learn_bpe(words, freqs, n_tokens, specials):
    """Classic BPE on a word->frequency table; returns the piece vocabulary and each word's segmentation."""
    segs = [["_" + w[0]] + list(w[1:]) for w in words]
    vocab = set(specials)
    for s in segs:
        vocab.update(s)
    merges = 0
    while len(vocab) < n_tokens:
        pairs = Counter()
        for s, f in zip(segs, freqs):
            for a, b in zip(s, s[1:]):
                pairs[a, b] += f
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        new = a + b
        for i, s in enumerate(segs):
            if len(s) < 2:
                continue
            out, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and s[j] == a and s[j + 1] == b:
                    out.append(new)
                    j += 2
                else:
                    out.append(s[j])
                    j += 1
            segs[i] = out
        vocab.add(new)
        merges += 1
    return sorted(vocab, key=lambda p: (p not in specials, p)), segs, merges


def main(src, out, NT=1024):
    t0 = time.time()
    D = np.load(src)
    words = [str(w) for w in D["vocab"]]
    V = len(words)
    specials = words[:2]                               # <unk>, <eos>: one token each
    f = D["cnt_full"].astype(np.int64)
    pieces, segs, merges = learn_bpe(words[2:], f[2:], NT, specials)
    segs = [[w] for w in specials] + segs
    pid = {p: i for i, p in enumerate(pieces)}
    L = np.array([len(s) for s in segs])
    maxlen = int(L.max())
    seg_tab = np.full((V, maxlen), -1, np.int32)
    pref_tab = np.full((V, maxlen), -1, np.int32)
    wid_of = {w: i for i, w in enumerate(words)}
    for w, s in enumerate(segs):
        seg_tab[w, :len(s)] = [pid[p] for p in s]
        if w < 2:
            pref_tab[w, 0] = w
            continue
        for j in range(len(s)):
            pref_tab[w, j] = wid_of.get("".join(s[:j + 1])[1:], -1)
    tok_share = (f * (L > 1)).sum() / f.sum()
    print(f"BPE: {len(pieces)} pieces ({merges} merges); multi-token word types {(L[2:] > 1).mean():.3f}, "
          f"share of word tokens that are multi-piece {tok_share:.3f}, mean pieces/word {(f * L).sum() / f.sum():.3f}, "
          f"max {maxlen}, {time.time() - t0:.0f}s", flush=True)

    res = dict(NT=len(pieces), V=V, K=int(D["K"]), pieces=np.array(pieces), seg_len=L, seg_tab=seg_tab,
               pref_tab=pref_tab, cls_oracle=D["cls_oracle"], cnt_full=D["cnt_full"], n_full=D["n_full"])
    for S in (1, 4, 16):
        res[f"cnt_S{S}"] = D[f"cnt_S{S}"]
        res[f"cls_S{S}"] = D[f"cls_S{S}"]
    for split in ("train", "val", "test"):
        w = D[split].astype(np.int32)
        n = L[w]
        occ = np.repeat(np.arange(len(w), dtype=np.int32), n)
        j = np.arange(len(occ)) - np.repeat(np.cumsum(n) - n, n)   # piece index within its word
        wid = w[occ]
        res[f"{split}_tok"] = seg_tab[wid, j].astype(np.int16)
        res[f"{split}_wid"] = wid.astype(np.int16)
        res[f"{split}_pref"] = pref_tab[wid, j].astype(np.int16)
        res[f"{split}_occ"] = occ
        res[f"{split}_woff"] = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)  # token offset of word i
        print(f"{split}: {len(w)} words -> {len(occ)} tokens ({len(occ) / len(w):.3f} per word)", flush=True)
    np.savez(out, **res)
    for w in ("the", "said", "lily", "playing", "happily", "dinosaur", "whistle", "spaghetti"):
        if w in wid_of:
            print(f"  {w:10s} -> {[pieces[p] for p in seg_tab[wid_of[w]] if p >= 0]}  "
                  f"pref {[words[x] if x >= 0 else '-' for x in pref_tab[wid_of[w]] if x != -2][:L[wid_of[w]]]}")
    print("wrote", out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1024)
