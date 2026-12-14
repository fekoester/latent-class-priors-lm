# FineWeb first pass (seed 0, d384 / 6 layers, 100M tokens, val = 10M tokens, nats/token)

| arm | val | delta vs plain | table params |
|---|---|---|---|
| plain | 4.5176 | | |
| bh (hashed bigram, 251,520 rows) | 4.5157 | -0.002 | +96.6M |
| bh-bwd1 (strong decay on H) | 4.5000 | **-0.018** | +96.6M |
| bhc (H + class bigram B) | 4.5617 | **+0.044** | +122.0M |
| bhc-bwd1 | 4.5322 | +0.015 | +122.0M |
| tc (token-class code) | 4.5271 | +0.009 | +0.1M |

All arms run at the same ~53-55k tokens/s: the tables cost memory, not compute.

Delta vs plain by training count of the input bigram (prev, cur):

| bigram count | share of val | bh | bh-bwd1 | bhc | bhc-bwd1 |
|---|---|---|---|---|---|
| 0 (unseen) | 8.4% | +0.058 | +0.020 | **+0.252** | +0.178 |
| 1-9 | 12.5% | +0.030 | +0.003 | +0.127 | +0.075 |
| 10-99 | 22.7% | -0.016 | -0.033 | +0.040 | +0.002 |
| 100-999 | 24.5% | -0.017 | -0.029 | +0.001 | -0.020 |
| 1k-10k | 17.9% | -0.009 | -0.017 | -0.005 | -0.018 |
| 10k-100k | 8.9% | -0.009 | -0.015 | -0.018 | -0.021 |
| 100k+ | 5.1% | -0.006 | -0.016 | +0.008 | -0.004 |

By training count of the target token, bhc is worse on rarer targets (+0.25 for targets seen 100-999 times, +0.10 at
1k-10k) and slightly better on the most frequent ones (-0.018 at 100k+).

Readings:
- The hashed bigram table helps only with strong decay (-0.018), and hurts on unseen/rare bigrams (collision noise).
- The class-bigram table hurts, and the damage is concentrated exactly where the prior was supposed to help: unseen and
  rare bigrams and rare target tokens. It helps early (step 500: val 5.61 vs 5.76) and falls behind by step 1500
  (4.96 vs 4.91): consistent with a shortcut (an easy, coarse class-pair feature that the model leans on, biasing
  predictions toward class-typical frequent continuations), not with overfitting. Train loss is also higher.
- Scale check on the tc run (step 1500): class-table row norm 0.47 vs token-embedding row norm 1.04, so the class
  table does not simply swamp the token embedding (B itself was not saved).
- Opposite to TinyStories (word level, 512 pieces), where the class prior helped once well estimated.
Not run (project stopped): bc, and the controls bhr (random classes), bhr-bwd1, bh-rows317569 (same parameters as bhc).
