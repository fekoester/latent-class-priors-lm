# Stage 0: headroom check for a speedrun test of the class-code input (no training)

Question: is the gain we measured in the TinyStories BPE bridge large enough to be resolvable on the
modded-nanogpt GPT-2 (124M) FineWeb benchmark, relative to the community's own noise and to their bigram hash?

## Method

1. `stage0_lm.py`: OpenAI GPT-2 small (as a proxy for a speedrun-quality model, val loss ~3.3) scores 4M tokens of
   the speedrun's own val shard (`kjj0/fineweb10B-gpt2`, `fineweb_val_000000.bin`), 1024 window / 512 stride.
2. `stage0_words.py`: tokens are grouped into words (letter runs; leading-space token starts a word). Each val word
   gets its training count from one 100M-token train shard, scaled to the training budget D. Loss is split by
   (count bucket, single/multi-token word).
3. `stage0_toygain.py`: the toy's relative word-NLL gain of the class-input arm over plain, per (count bucket,
   single/multi-piece), pooled over paired seeds. Prediction: delta L = sum over buckets of share_b * g_b.

## Results (`stage0_report.txt`)

- GPT-2 small on the speedrun val shard: 3.357 nats/token. Word tokens carry 91% of the loss. Multi-token words are
  10% of words and 20.5% of the loss. 70% of the loss sits on single-token words with >= 1000 training occurrences.
- In the toy, the class-code gain is roughly uniform in word frequency: 1.2-2.3% of word NLL at d=512 in every
  count bucket, single- and multi-piece alike. It is not a rare-word effect at the relative level. This matches
  the constant m(N) ~ 1.24: it acts like extra capacity.
- Predicted delta L for a 124M run at D = 1.57B tokens (record #11 budget: 3000 steps x 524,288 tokens):
  - all words, toy d=512 gains: 0.039 nats (1.2%); d=64/128 gains: 0.061-0.081.
  - only the multi-token (detokenization) part: 0.004-0.008 nats.
  - scaling-law transfer, m = 1.24 at fixed N with a Chinchilla fit: 0.053 nats.
  - class vocabulary coverage: top 16k words cover 89% of word occurrences and 70% of the loss (77% of the word
    loss). So scale the all-words numbers by about 0.8 if the class code only covers the top 16k words.
- Community noise: final val loss std 0.0018 (record #17, 1261 runs) and 0.0012 (record #62, 6 runs). The
  bigram hash (record #62) bought -5.1 s of ~104 s (about 5% of time). Its loss-at-fixed-steps gain was not
  reported separately.

## Verdict

Go. Even the pessimistic, detokenization-only estimate (0.004-0.008) is 2-6x the single-run std (paired
differences are tighter still). The optimistic estimate (0.03-0.05) would be 20-40 sigma and far above what record
#62 bought. The open question Stage 0 cannot answer: the toy's uniform gain is a capacity effect of a 2-layer
model, and a 12-layer 124M model may build the same class features cheaply in its first layer. That is exactly
what Stage 1 (record #11 vs +class vs +bigram hash vs both) measures.
