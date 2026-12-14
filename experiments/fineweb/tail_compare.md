# Rare-unit mass vs data size: FineWeb vs TinyStories (both GPT-2 tokens)

Share of training positions whose unit was seen < 10 / < 100 times in the first D tokens (`tail_compare.py`).

| D | TS unigram <10 | FW unigram <10 | TS bigram <10 / <100 | FW bigram <10 / <100 | TS trigram <10 / <100 | FW trigram <10 / <100 | bigram types TS / FW |
|---|---|---|---|---|---|---|---|
| 1M | 1.2% | 9.0% | 19.8% / 47.8% | 63.1% / 85.0% | 51.3% / 79.0% | 91.6% / 98.1% | 0.11M / 0.43M |
| 3M | 0.5% | 3.4% | 12.3% / 33.8% | 52.6% / 77.7% | 38.9% / 67.4% | 87.4% / 96.6% | 0.20M / 1.00M |
| 10M | 0.2% | 0.4% | 6.9% / 21.3% | 40.1% / 67.8% | 27.2% / 53.1% | 80.7% / 93.7% | 0.38M / 2.43M |
| 30M | 0.1% | 0.0% | 4.0% / 13.1% | 28.8% / 56.6% | 18.7% / 40.6% | 72.4% / 89.4% | 0.65M / 5.19M |
| 100M | 0.0% | 0.0% | 2.1% / 7.4% | 19.3% / 43.1% | 11.9% / 28.4% | 61.8% / 82.6% | 1.15M / 11.51M |

TinyStories: 21,444 distinct GPT-2 tokens in 100M tokens; FineWeb: ~50k.

- Decay of the rare-bigram share (<10x) per decade of data: TinyStories x0.33 (~D^-0.49), FineWeb x0.55 (~D^-0.26).
  Trigrams: TinyStories ~D^-0.32, FineWeb ~D^-0.09.
- FineWeb at 100M tokens is as bigram-sparse as TinyStories at ~1M tokens, and its trigrams are sparser than
  TinyStories bigrams at 1M. Extrapolating D^-0.26, FineWeb reaches TinyStories' 100M-token bigram sparsity (2%) only
  around 10^11-10^12 tokens.
- Unigrams (the 50k token embedding) are not in the variance regime on either corpus beyond ~10M tokens.
- Class-bigram prior quality (K=256 on FineWeb: 66k rows, ~1500 counts/row at 100M) is between TinyStories S4 and S16,
  while the exact bigram table is as sparse as TinyStories S1: sparse table + well-estimated prior is the regime where
  hierarchical shrinkage should help most.
