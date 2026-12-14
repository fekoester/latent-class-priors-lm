# FineWeb class-prior test (GPT-2 tokens)

Does a class prior help sparse embedding tables in the variance-dominated regime on real text?
Data: modded-nanogpt FineWeb shards (GPT-2 tokens), downloaded into ../stage0/data (symlinked as data/).

- `fw_prep.py`: token classes (K=256) from the first 100M training tokens: left/right context counts over the 2000
  most frequent tokens -> PPMI -> rank-128 SVD -> k-means. Also unigram and bigram counts for bucketed evaluation.
  100M tokens: 11.5M distinct bigrams, 61% of bigram types seen once (7.0% of positions), 19.3% of positions are
  bigrams seen < 10 times. Example classes: `, and of in for` / `make see help find` / `people children women` /
  `water coffee wine fish` / `New South North Lake` / years / suffixes `ley ton ville`.
- `fw_train.py`: GPT (d384, 6 layers, tied 50k embeddings) with input-side tables: token class (tc), hashed token
  bigram (bh, 5 x 50304 rows, the modded-nanogpt bigram size), class bigram (bc), both (bhc); -bwdX decay on the
  hash table. Single pass over D tokens, AdamW, linear decay. Eval on 10M val tokens with buckets by target-token
  and input-bigram training counts.
- `run_fw1.sh`: first pass, seed 0, 7 arms, 100M tokens.
