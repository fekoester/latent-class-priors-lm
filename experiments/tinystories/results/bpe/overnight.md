# Overnight controls, 13-14 Dec 2026 (199 runs, 2-layer unless -L4, 3 seeds unless noted)

Seed-paired delta vs plain, test nats/word (negative = better). Full table: `python overnight_summary.py`.
"intrain" / "inexclst" use classes built from the run's own training split (cls_S<S>); "in" / "inexcls" use
oracle classes from the full 525M-word corpus, which at S1/S4 carry outside data.

## 1. The class-vs-table crossover does not survive regularization or fair classes

| S | d | in (oracle) | intrain | inexact (wd 0.1) | best regularized exact (selected on val) | best exact + train classes (val) |
|---|---|---|---|---|---|---|
| 1M | 64 | -0.094 | -0.065 | -0.052 | -0.110 (wd1) | -0.084 (wd4) |
| 1M | 128 | -0.044 | -0.024 | +0.072 | -0.076 (row dropout 0.6) | -0.041 (wd16) |
| 4M | 64 | -0.100 | -0.061 | -0.197 | -0.197 (unreg.) | -0.198 (unreg.) |
| 4M | 128 | -0.061 | -0.041 | -0.124 | -0.124 (unreg.) | -0.120 (unreg.) |

- Part of the class code's lead at 1M words came from oracle classes (outside data): train-split classes give
  0.03-0.02 less.
- A regularized exact table beats train-split classes at every (S, d) tested. The "classes win at small data"
  crossover was an artefact of an unregularized table plus oracle classes.
- At d256 / S1: intrain -0.011, inexact +0.068, inexclst +0.062 (d256 S4 incomplete at write time).

## 2. Hierarchical shrinkage: at equal decay, shrinking toward the class vector beats shrinking toward zero

inexclst-wdX minus inexact-wdX (same weight decay X on the table; with classes the decay pulls each word's total
vector toward its class vector C[class]):

| S | d | wd4 | wd16 |
|---|---|---|---|
| 1M | 64 | -0.051 | -0.091 |
| 1M | 128 | -0.003 | -0.021 |
| 4M | 64 | -0.021 | -0.092 |
| 4M | 128 | -0.043 | -0.037 |

8 of 8 cells favour the class prior (it matters more the stronger the shrinkage), but decay is not the best regularizer
for the table (row dropout and the default wd were better), and with the best regularizer classes add little.

## 3. Random vs real classes (semantic part), 6 seeds at d128 S16

intrain - inrand per seed: -0.049 -0.053 -0.070 -0.064 -0.040 -0.021; mean -0.050, paired t = -6.8 (5 dof).
intrain -0.053 +- 0.007 vs plain, inrand -0.004 +- 0.017. With train-split classes the semantic part is
0.017 / 0.018 / 0.050 at S1 / S4 / S16 (d128) and 0.045 / 0.013 / 0.047 (d64): it grows with data at d128 because the
classes themselves are better estimated.

## 4. Classes beat a parameter-matched learned code at 16M words

inexact-r2 (learned rank-2 word table, 486k params = class code): d128 -0.029 / -0.034 / -0.023 at S1/S4/S16 vs intrain
-0.024 / -0.041 / -0.053; d64 S16 -0.032 vs -0.091. Tie at small data, class code ahead by 0.03-0.06 at S16.

## 5. Depth: 4 layers shrink the gains by about a third (d128)

| S | arm | L2 | L4 |
|---|---|---|---|
| 16M | intrain | -0.053 | -0.037 +- 0.007 |
| 16M | inrand | -0.004 | -0.022 +- 0.027 |
| 16M | inexact | -0.138 | -0.106 +- 0.008 |
| 16M | inexclst | -0.145 | -0.111 +- 0.007 |
| 1M | intrain | -0.024 | -0.023 +- 0.007 |
| 1M | inexact | +0.072 | +0.028 +- 0.010 |

Semantic part at L4 (intrain - inrand per seed): -0.015 / +0.010 / -0.040, mean -0.015 (not significant with 3 seeds).

## 6. Variance regime: hashed word-bigram table with a class-bigram prior

Delta vs plain (nats/word). inbh = exact word table + hashed (prev word, prefix word) table (2^18 rows, zero init);
inbc = + class-bigram table ((K+1)^2 = 4225 rows); inbhc = both; -bwd4 = weight decay 4 on the hash table.

| S | d | inexact | inbh | inbhc | inbh-bwd4 | inbhc-bwd4 | inbc |
|---|---|---|---|---|---|---|---|
| 1M | 64 | -0.052 | +0.342 | +0.319 | -0.033 | +0.030 | +0.017 |
| 1M | 128 | +0.072 | +0.459 | +0.439 | +0.201 | +0.228 | +0.142 |
| 4M | 64 | -0.197 | +0.131 | +0.149 | -0.302 | -0.312 | -0.251 |
| 4M | 128 | -0.124 | +0.121 | +0.097 | -0.135 | -0.114 | -0.130 |
| 16M | 64 | -0.228 | -0.442 | -0.457 | -0.331 | -0.374 | -0.314 |
| 16M | 128 | -0.138 | -0.200 | **-0.229** | -0.155 | -0.212 | -0.169 |

Class-bigram prior, per seed (inbhc - inbh / inbhc-bwd4 - inbh-bwd4):

| S | d | default decay | strong decay (4) |
|---|---|---|---|
| 1M | 64 | -0.020 -0.033 -0.016 | +0.073 +0.049 +0.066 |
| 1M | 128 | -0.023 -0.025 -0.012 | +0.036 +0.023 +0.020 |
| 4M | 64 | -0.015 -0.031 -0.025 | -0.034 -0.003 +0.008 |
| 4M | 128 | -0.034 -0.018 -0.019 | +0.019 +0.024 +0.023 |
| 16M | 64 | -0.034 +0.011 -0.022 | -0.067 -0.012 -0.048 |
| 16M | 128 | -0.026 -0.016 -0.046 | -0.056 -0.040 -0.073 |

- The unregularized hash table is catastrophic at small data (variance regime confirmed); strong decay is the big lever.
- The class-bigram prior helps by ~0.02 when the hash table is under-regularized, not when it is strongly decayed.
- With default decay the class-bigram prior helps in 17 of 18 seed pairs (about -0.02), at every data size.
- Under strong shrinkage it hurts at 1M words and helps at 16M words (6 of 6 pairs, -0.04 to -0.07): shrinking toward
  the class bigram costs less than shrinking toward zero once the class bigram is well estimated (16M words: ~5300
  counts per class-bigram row), as hierarchical (empirical-Bayes) shrinkage predicts.
- At 1M words the class-bigram table itself overfits (4225 rows on 1.4M positions, ~330 counts per row): a prior only
  helps when it is far better estimated than the table it regularizes.
