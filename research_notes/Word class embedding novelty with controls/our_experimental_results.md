# Controls for the class-input gain (BPE bridge, S = 16M words, 2-layer, 3 seeds)

Test nats/word (paired-seed delta vs plain in brackets):

| d | plain | in (oracle classes) | intrain (train-split classes) | inrand (random classes, same K and sizes) | plain d144 (1.24x params) |
|---|---|---|---|---|---|
| 64 | 3.0193 | 2.9423 (-0.077) | 2.9281 (-0.091) | 2.9754 (-0.044) | |
| 128 | 2.5332 | 2.4754 (-0.058) | 2.4797 (-0.054) | 2.5374 (+0.004) | 2.4913 (-0.042) |

Per-seed deltas: d128 in -0.071/-0.040/-0.062, intrain -0.053/-0.055/-0.052, inrand -0.003/-0.002/+0.018;
d64 in -0.079/-0.063/-0.088, intrain -0.059/-0.071/-0.143, inrand -0.028/-0.027/-0.077.

Readings:
- Not test-set leakage: classes built from the training split only give the same gain as the full-corpus classes.
- Not generic capacity/optimisation of a K-row table: random classes (same parameters, same table, random
  membership) give nothing at d128 (+0.004) and about half the gain at d64 (a coarse 64-bucket hash of the prefix
  word = word-identity / detokenization help that vanishes by d128).
- Semantic part (real minus random classes): d64 0.033 (oracle) / 0.047 (train-split); d128 0.062 / 0.058.
  It does not shrink from d64 to d128, while the identity part disappears.
- In size, real classes match or beat a plain model with 1.24x the parameters (d144): 2.475/2.480 vs 2.491
  (about 1-1.5 sigma), consistent with m ~ 1.24-1.26 from the width sweep.
- Per-word gain profiles are too noisy to compare word by word (seed split-half reliability 0.02-0.1). The
  semantic part (in - inrand) is larger for rarer words (n-weighted regression on log count, t = -3.8 at d128,
  -2.9 at d64), the direction sharing predicts. Bucket-level details are in cap_check.py output.
Scripts: bpe_train.py (arms inrand, intrain), cap_check.py.

## Exact prefix-word table (S16, 3 seeds)

Arms: `inexact` adds X[pref] (one row per word type, V = 4096 + pad, +524k params at d128) to the token embedding,
`inexcls` adds X[pref] + C[class(pref)]. No sharing in `inexact`; `inexcls - inexact` = class sharing on top of identity.

| d | plain | in | inexact | inexcls | inexcls - inexact (per seed) |
|---|---|---|---|---|---|
| 64 | 3.0193 (141k) | 2.9423 (-0.077, 145k) | 2.7917 (-0.228, 403k) | 2.7684 (-0.251, 407k) | -0.016 / -0.011 / -0.044 (mean -0.023) |
| 128 | 2.5332 (478k) | 2.4754 (-0.058, 486k) | 2.3956 (-0.138, 1002k) | 2.3829 (-0.150, 1010k) | +0.005 / -0.011 / -0.032 (mean -0.013) |

Plain-equivalent size (log-linear interpolation on the plain S16 width curve 141k/478k/593k/1.74M):
- inexact d64 ~ 249k, d128 ~ 849k. Per total parameter m = 0.62 / 0.85 (worse than widening); per dense
  (non-table) parameter m = 1.77 / 1.78 (the table adds no matmul FLOPs, only a gather).
- inexcls d64 ~ 264k, d128 ~ 890k.
- The class code alone (64 rows) recovers 34% (d64) / 42% (d128) of the exact table's gain with 1.6% of its rows (64 of 4097).

Readings:
- Word identity at the input is the larger effect in this toy (512-piece BPE, 1.39 pieces/word, 2 layers): the model
  has trouble composing the word from its pieces. This is the detokenization / n-gram-embedding effect already
  known from Over-Encoding, Engram, MoWE and the modded-nanogpt bigram hash.
- On top of exact identity, classes still help a little (all 3 seeds at d64, 2 of 3 at d128; about 10% of the table's
  gain). This is the class-sharing residual that Goodman (2001) found for n-gram clusters interpolated with word models.
- Scripts: bpe_train.py (arms inexact, inexcls), exact_check.py.

## Data axis: exact table vs class code (S = 1M / 4M / 16M training words, 3 seeds)

Paired-seed delta vs plain, nats/word (test):

| S | d | in (class, 64 rows) | inexact (4097 rows) | inexcls | inexcls - inexact per seed |
|---|---|---|---|---|---|
| 1M | 64 | -0.094 | -0.052 | -0.076 | -0.004 / -0.020 / -0.048 |
| 1M | 128 | -0.044 | **+0.072** (hurts) | +0.061 | -0.009 / -0.018 / -0.006 |
| 4M | 64 | -0.100 | -0.197 | -0.226 | -0.011 / -0.020 / -0.055 |
| 4M | 128 | -0.061 | -0.124 | -0.126 | -0.017 / +0.011 / -0.003 |
| 16M | 64 | -0.077 | -0.228 | -0.251 | -0.016 / -0.011 / -0.044 |
| 16M | 128 | -0.058 | -0.138 | -0.150 | +0.005 / -0.011 / -0.032 |

Readings:
- Crossover: at 1M words the shared class code beats the exact identity table (by 0.04 at d64, 0.12 at d128); by
  4M words the exact table wins by about 2x. At S1 d128 the exact table overfits (train 1.51 vs val 2.12 nats/piece,
  early-stopped at 4k steps) and ends worse than plain under early stopping. The class code's gain is roughly flat in S
  (0.04-0.10), while the exact table's gain grows with data (d128: +0.072 -> -0.124 -> -0.138).
- Classes on top of the exact table help in 16 of 18 seed pairs (mean -0.016 nats/word, sign test p ~ 0.001), a small
  but consistent sharing residual at every data size, as in Goodman (2001) for interpolated class n-grams.

## Earlier results (from the first report; still valid)
Setup: TinyStories, 512-piece BPE, 2-layer transformer, 1.39 pieces/word. Class code e_t = E_tok + C[class(pref_t)],
pref_t = causal prefix word (dictionary word spelled by the current word's pieces so far), K=64 classes from bigram
statistics. Effective-parameter multiplier m defined by L_plain(mN) = L_in(N).
- Width sweep at S16 (d32..d512, 45k..6.6M params): m = 1.24 / 1.21 / 1.26 / 1.27 / 1.24 at d32/64/128/256/512,
  slope of ln m vs ln N ~ 0.003 (constant multiplier). Shared-alpha fit L = E + A N^-alpha: E=1.745, alpha=0.395 for both
  arms, A_in/A_plain = 0.931 -> m ~ 1.20. Class params not counted in N (lowers m by 0.5-1.7%).
- Auxiliary class-prediction loss ("aux") gives no gain; "both" ~ "in". Steps-to-target ratio 0.34-0.49.
- Stage 0: GPT-2 small on the modded-nanogpt FineWeb val shard: 3.357 nats/token; multi-token words are 10% of words and
  20.5% of the loss. Predicted delta-L for a word-class code at 124M: 0.004-0.08 depending on assumptions.
- modded-nanogpt already has a hashed bigram embedding (record #62) and a hashed n-gram table (record #92); a
  speedrun-scale test would need the class code on top of those.
