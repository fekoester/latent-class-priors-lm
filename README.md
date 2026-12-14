# Latent word-class priors for language-model embeddings

**Does it help a language model to share an embedding vector across each word's distributional class? A complete record of a stopped project: toy worlds, TinyStories with controls, and FineWeb, including what did not work.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: stopped](https://img.shields.io/badge/status-stopped%20(Dec%202026)-lightgrey.svg)](#4-lessons)
[![Data: CSV](https://img.shields.io/badge/data-444%20runs%20(CSV)-blue.svg)](data/)
[![Negative result](https://img.shields.io/badge/includes-negative%20results-orange.svg)](#24-fineweb-gpt-2-tokens-d384-6-layers-100m-tokens-seed-0)

<p align="center">
  <img src="docs/summary.png" width="900" alt="Paired loss deltas vs plain for the TinyStories control arms, and FineWeb loss deltas by bigram count">
  <br>
  <em>(a) TinyStories BPE bridge, 16M training words: test loss of each arm minus the plain model, paired by seed
  (mean ± s.e., small dots single seeds). Random classes give nothing at d = 128; the exact word table is the
  largest effect. (b) FineWeb: the class-bigram table hurts most on unseen and rare bigrams, the positions it was
  meant to help. Made by <code>experiments/make_summary_figure.py</code> from the CSVs in <code>data/</code>.</em>
</p>

**Status: stopped (December 2026).** This is a complete record of a small research project, including the parts that did not work out.

The question: does it help a language model to give each token, from the start, a vector shared with its *class*? Classes here means distributional word classes (Brown-style, spectral clustering of context statistics), like "villages" of similar words. Is that worth more than its parameter count, and where?

We followed the question through four settings:

1. synthetic fact worlds;
2. TinyStories at the word level;
3. TinyStories with a sub-word (BPE) tokenizer, with controls;
4. FineWeb with GPT-2 tokens.

**Short answer.**
- In synthetic worlds and on TinyStories the class prior is real, and it is *semantic*: random classes of the same size give nothing. In parameter terms it acts like a constant ~1.24× effective-parameter multiplier.
- Most of the practically useful gain in a BPE model, however, comes from **word / n-gram identity tables** (already known: Over-Encoding, Engram, MoWE, the modded-nanogpt bigram hash).
- Classes add a small, consistent residual on top of those tables, and they are a good *shrinkage target* for them.
- In the first FineWeb run (one seed, 100M tokens), a class-bigram table **hurt**. The damage was concentrated on exactly the rare bigrams it was meant to help. We stopped there.

The rest of this README is the overview. The detailed logs, scripts and every table are in `experiments/`. The literature reviews are in `reports/` and `research_notes/`. All run results are in machine-readable form in `data/`.

---

## 1. The idea in one equation

A plain LM embeds token t as E_t. The class-prior model adds a shared code:

$$ e_t = E_t + C_{c(t)}, \qquad c: \text{vocab} \to \{1,\dots,K\} $$

The class map c is computed *before* training, without supervision: PPMI over left/right context counts, then a truncated SVD/eigendecomposition, row normalisation, and k-means.

The motivation is hierarchical (empirical-Bayes) shrinkage. Suppose a word seen n times has a noisy statistic with per-observation variance σ², and words of the same class scatter around their class mean with variance τ². Then the posterior mean pulls the word towards its class with weight σ²/(σ² + nτ²). The risk reduction relative to the word's own estimate is

$$ \Delta(n) = \frac{\sigma^4}{n\,(n\tau^2 + \sigma^2)} . $$

This is large in the Zipf tail and vanishes for frequent words. Gradient descent on E alone has no mechanism that pools rare words with their class. The prior hard-codes that pooling.

Later variants in the BPE and FineWeb parts:

- the code is indexed by the class of the **causal prefix word** (the dictionary word spelled by the pieces so far);
- an **exact prefix-word table** X[pref];
- a **hashed word/token-bigram table** H[hash(prev, cur)];
- a **class-bigram table** B[c(prev), c(cur)], which acts as a prior that H shrinks towards.

## 2. Chronology and main results

### 2.1 Synthetic fact worlds (`experiments/`, JAX, CPU)

Setup: 512 names and facts `X rel Y`. Names live in hidden "villages", and a fact's Y lies in X's village.

| finding | number |
|---|---|
| Random facts are stored at ~2 bits/param (as in Allen-Zhu & Li) | 2.06 bits/param at R=4 |
| Gradient descent never discovers the villages in its embeddings | probe NMI ≈ chance at every width 4–24 |
| Spectral clustering of the fact graph recovers them; fixed codes ≈ oracle | P95 drops 5217 → 4286 params (village R=2) |
| Zipf/DC-SBM world, held-out facts: spectral codes at d=8 match plain at d=64 | held-out village mass 0.40 vs 0.40 (best checkpoint), chance 0.11, Bayes 0.8 |
| Width closes the plain-vs-oracle gap only slowly | excess over Bayes ∝ d^-0.4 (≈ N^-0.2); oracle-at-256 needs ~10³× params |
| More facts per entity closes it fast | gap ∝ F^-0.45 |

Side result: normalised-adjacency clustering over-splits large sparse communities, because of the Kesten–McKay bulk edge. The Bethe Hessian fixes the large communities but merges the small, sub-detectable ones. See `experiments/README.md` §Zipf.

<p align="center">
  <img src="experiments/results/scale.png" width="900" alt="Held-out village mass vs width, excess-loss fits, training curves, compute frontier, village size and calibration">
  <br>
  <em>Toy-world scaling study: held-out probability mass on an entity's true village for plain models, weight decay,
  spectral codes and oracle codes, against width (a), with power-law vs plateau fits (b), over training (c), on a
  compute frontier (d), by village size (e) and on noise facts (f).</em>
</p>

### 2.2 TinyStories, word level (V=4096, K=64 classes, 2-layer transformer, Modal L4s)

- Token-averaged gain is 0.01–0.04 nats. Per word the gain is large in the tail: ~1 nat on unseen words, 0.1–0.2 nats on words seen 1–9 times.
- The gap curves for three corpus sizes **collapse** on training count n, with gap ∝ n^-b, b ≈ 0.2–0.5. That is shallower than the 1/n of Δ(n). It is not an undertraining artefact: it survives training to convergence.
- **Data multiplier** k, defined by L_plain(kS) = L_prior(S): k ≈ 1.5–3 where the model is data-limited (d ≥ 64), roughly uniform in frequency.
- Where the model is capacity-limited, the prior is worth only ~10–15 % more width.
- Classes computed from the training subset only are as good as classes from the full corpus.

<p align="center">
  <img src="experiments/tinystories/results/ts_results.png" width="900" alt="TinyStories word-level results: test loss, gain by word frequency, collapse in training count, width, class mass">
  <br>
  <em>TinyStories, word level: overall test loss (a), the class-prior gain by training count of the input word (b),
  the collapse of the gap across corpus sizes with n^-1/2 and n^-1 guides (c), whether width closes the gap (d, e),
  and the mass put on the next word's class (f).</em>
</p>

<p align="center">
  <img src="experiments/tinystories/results/conv/k.png" width="900" alt="Per-word learning curves and the data multiplier k of oracle and spectral classes">
  <br>
  <em>Converged runs: per-word learning curves (a) and the data multiplier k, defined by L_plain(k n) = L_prior(n),
  for oracle classes (b) and classes computed on the training subset (c).</em>
</p>

### 2.3 TinyStories, BPE bridge (512-piece BPE, 1.39 pieces/word, local AMD GPU)

Same word streams, re-tokenised. The class code is indexed by the causal prefix word.

**Effective-parameter multiplier.** m is defined by L_plain(mN) = L_class(N). Over widths d = 32 … 512 (45k → 6.6M params, 16M training words):

| d | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| m | 1.24 | 1.21 | 1.26 | 1.27 | 1.24 |

A constant multiplier. With a shared-exponent fit L = E + A·N^-α (E = 1.745, α = 0.395), it is a constant shift in log N.

**Controls** (16M words; Δ = test nats/word vs plain, paired seeds):

| arm | params added (d128) | Δ d64 | Δ d128 |
|---|---|---|---|
| class code, full-corpus classes | 65·d | −0.077 | −0.058 |
| class code, train-split classes | 65·d | −0.091 | −0.054 |
| **random** classes (same K and sizes) | 65·d | −0.044 | **+0.004** |
| plain at 1.24× params (d144) | — | | −0.042 |
| exact prefix-word table (4097 rows) | 524k | −0.228 | −0.138 |
| exact table + class code | 532k | −0.251 | −0.150 |
| learned rank-2 word table (param-matched to class code) | 65·d | −0.032 | −0.023 |

- **Semantic part** (train classes − random classes, d128, 6 seeds): −0.050 nats/word, paired t = −6.8.
- At d64 random classes still give half the gain. They act as a coarse hash of word identity, and that part disappears by d128.
- **Identity is the bigger effect.** The exact word table gives 2–3× the class-code gain. The class code recovers 34–42 % of it with 1.6 % of the rows.
- Classes on top of the exact table: −0.016 nats/word, 16/18 seed pairs, sign test p ≈ 0.001. This is Goodman's (2001) class-interpolation residual.
- **A crossover that did not survive.** At first, class codes appeared to beat the exact table at 1M words. That was an artefact of an unregularised table plus classes built from outside data. With train-split classes and a table regulariser chosen on validation, the exact table wins at every (S, d).
- **Hierarchical shrinkage works as predicted.** At equal weight decay on the word table, decaying towards the class vector beats decaying towards zero in 8/8 cells. The effect is larger the stronger the decay.
- **Depth.** 4 layers shrink all gains by about a third. The semantic part at L4 (−0.015) is not significant with 3 seeds.

**Variance regime: hashed word-bigram table (2^18 rows) plus class-bigram prior.**
- The unregularised hash table is catastrophic at small data: up to +0.46 nats/word at 1M words. Strong decay is the main lever.
- With default decay, the class-bigram prior helps by ~0.02 (17/18 seed pairs).
- Under strong decay, the class-bigram prior hurts at 1M words, where the prior itself is poorly estimated (~330 counts per row). It helps at 16M words (−0.04 to −0.07, 6/6 pairs). This is the empirical-Bayes prediction: a prior helps only when it is much better estimated than the table it regularises.

### 2.4 FineWeb, GPT-2 tokens (d384, 6 layers, 100M tokens, seed 0)

Why FineWeb? `experiments/fineweb/tail_compare.py` shows that web text is far deeper in the variance regime than TinyStories.

| at 100M tokens | TinyStories | FineWeb |
|---|---|---|
| positions in bigrams seen < 10× | 2.1 % | 19.3 % |
| positions in trigrams seen < 10× | 11.9 % | 61.8 % |
| rare-bigram share decays as | D^-0.49 | D^-0.26 |

Unigrams (the 50k token embedding itself) are *not* in the variance regime on either corpus beyond ~10M tokens.

Token classes: K=256, built from the PPMI of the top 2000 context tokens → rank-128 SVD → k-means. Example classes: `make see help find` / `people children women` / `water coffee wine fish`.

| arm | val nats/token | Δ vs plain | table params |
|---|---|---|---|
| plain | 4.5176 | | |
| hashed bigram H (251,520 rows) | 4.5157 | −0.002 | +96.6M |
| H, strong decay | 4.5000 | **−0.018** | +96.6M |
| H + class bigram B | 4.5617 | **+0.044** | +122M |
| H + B, strong decay | 4.5322 | +0.015 | +122M |
| token-class code | 4.5271 | +0.009 | +0.1M |

- The class-bigram table hurts most on **unseen bigrams (+0.25)** and **rare target tokens (+0.25)**. Those are exactly the positions the prior was meant to help.
- It is ahead early (step 500) and behind by step 1500. That pattern suggests a shortcut feature, not overfitting.
- It is not a scale mismatch: class-row norm 0.47 vs token-row norm 1.04.
- The tables cost no compute (all arms run at ~54k tok/s), only memory.
- Planned controls were cancelled when the project stopped: random-class bigram, and an H with the same parameter count as H+B. The FineWeb result is **one seed**.

## 3. What is known, what may be new

The literature review is `reports/Word class embedding novelty with controls.md` (~4800 words, with references). Summary:

| claim | status |
|---|---|
| n-gram / word-identity embedding tables help BPE models | **known**: Over-Encoding (Huang et al. 2025), Engram, MoWE, modded-nanogpt bigram hash, hash embeddings |
| class-based n-gram smoothing; class interpolation helps on top of word models | **known**: Brown et al. 1992, Goodman 2001 |
| word-cluster features for rare words | **known** (many variants, mostly pre-transformer or for NER/parsing) |
| constant effective-parameter multiplier (m ≈ 1.24) for a fixed unsupervised class code, d32–d512 | probably new as a measurement, small |
| random-vs-semantic class control isolating a semantic part (t = −6.8) that does not shrink with width, while the identity part does | plausibly new |
| shrinking an identity/hash table towards a class vector beats shrinking to zero (8/8), and helps only once the prior is well estimated | plausibly new for neural LMs; it is textbook empirical Bayes |
| class-bigram prior hurts on FineWeb at 100M tokens | negative result, one seed |

Note: both reports were written *before* the overnight controls in §2.3. The "class code beats the exact table at small data" crossover that the second report lists as plausibly new did **not** survive those controls and is withdrawn. Its suggestion to write a workshop paper predates that, and predates the FineWeb result.

Our honest assessment: the positive results are clean but small, and they come from 2–6-layer models. The one test at a realistic scale was negative. So we did not pursue publication.

## 4. Lessons

1. **Always run the random-membership control.** At d64, half of the "class" gain came from random classes acting as a hash.
2. **Regularise the baseline table before claiming a crossover.** An unregularised table plus oracle classes produced a "classes win at small data" result that vanished under fair conditions.
3. **Shrinkage targets matter more than shrinkage strength.** Pulling toward a class vector helps, but only once the class-level statistic is far better estimated than the item-level one.
4. **Corpus choice decides the regime.** TinyStories bigrams leave the variance regime by ~10M tokens; FineWeb bigrams are still deep in it at 100M.
5. **Embedding tables are free in FLOPs but not in optimisation.** A coarse, easy table (class bigram) can act as a shortcut that hurts the rare cases it was meant to help.

## 5. Repository layout

```
README.md                       this overview
docs/summary.png                summary figure (experiments/make_summary_figure.py)
data/
  tinystories_bpe_runs.csv      438 BPE-bridge runs (arm, d, layers, S, seed, params, test/val loss, regularisers)
  fineweb_runs.csv              6 FineWeb runs with per-bucket deltas
  README.md                     column descriptions
experiments/
  README.md                     detailed log: toy worlds, Zipf/DC-SBM, held-out scaling, TinyStories word level
  toyworld.py, zipfworld.py, heldout*.py, spectral_diag*.py, scale_*.py   synthetic worlds (JAX)
  results/                      toy-world results, figures, scaling summaries
  tinystories/
    ts_*.py                     word-level TinyStories (prep, train, Modal launcher, analysis, k-factor)
    bpe_prep.py, bpe_train.py   BPE bridge; all arms and modifiers (see the docstring)
    cap_check.py, exact_check.py, overnight_summary.py, bpe_width_m.py   analysis
    results/bpe/                controls.md, overnight.md, width_m.txt
    results/conv/               converged word-level runs, k-factor tables
  stage0/                       headroom estimate for a GPT-2/FineWeb speedrun test (no training)
  fineweb/                      fw_prep.py (token classes), fw_train.py (GPT + tables), tail_compare.py, results
reports/                        two literature / novelty reviews
research_notes/                 the underlying topic notes for those reviews
```

## 6. Reproducing

- **Toy worlds**: CPU, JAX + optax. See the `Run:` lines in `experiments/README.md`.
- **TinyStories word level**: `ts_prep.py` → `ts_train.py` (CPU/JAX). `ts_modal.py` runs the grid on Modal.
- **BPE bridge**: PyTorch.
  1. `bpe_prep.py <ts_prep.npz> <out.npz> 512`
  2. `bpe_train.py <arm> <d> <seed> <S_Mwords> <outdir>`
  - Arms: `plain in aux both inrand intrain inexact inexcls inexclst inbh inbc inbhc`.
  - Modifiers: `-wdX -drX -rN -LN -bwdX`.
  - `run_bpe_local.sh`, `run_overnight.sh` and `run_bigram.sh` are the queues used.
  - Scripts assume a python with torch in `$PY` and pin to cores 2–15; adjust as needed.
- **FineWeb**: download modded-nanogpt's `fineweb10B-gpt2` shards.
  1. `fw_prep.py`
  2. `fw_train.py <arm> <d> <layers> <seed> <D> <outdir>`
  - Arms: `plain tc bh bc bhc bhr bcr`. Modifiers: `-bwdX -ewdX -rowsN`.
- Hardware: the BPE and FineWeb runs used a single consumer AMD GPU (ROCm, bf16, `torch.compile`). A FineWeb 100M-token run takes ~30 min.

## Related projects

- [Causal-Convolution-Transformer-CCT](https://github.com/fekoester/Causal-Convolution-Transformer-CCT): GPT-style language model with a causal-convolution branch in every block.
- [LAERC](https://github.com/fekoester/LAERC): a language model built from frozen random reservoirs with a learned, content-dependent readout.
- [Shakespeare_Res](https://github.com/fekoester/Shakespeare_Res): reservoirs vs attention-enhanced reservoirs vs Transformers as character-level language models.
- [ctm-cifar-bench](https://github.com/fekoester/ctm-cifar-bench): continuous-thought-machine-style multi-tick refinement on CIFAR-10/100.

## Licence

MIT, see [LICENSE](LICENSE).
