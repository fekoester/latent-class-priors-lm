# Toy world: how many parameters does a transformer need to store a fact table?

World: 512 names, facts of the form `X <rel> Y`. Compare the parameters a tiny
2-layer transformer needs (99% recall) with the true description length K of the world:

| world | structure | K (bits) |
|---|---|---|
| random R | each X -> uniform Y, R relations | 512 * 9 * R |
| village R | 16 hidden villages of 32; Y is in X's village | log2(#partitions) + 512 * 5 * R |
| matching | symmetric perfect matching | log2(511!!) ≈ 1935 |

Run: `python toyworld.py <world> <R> results/sweep.jsonl 2,3,4,6,8,12,16,24 2`, then `python analyze.py`.

## Results (2-layer transformer, d = 2..24, 2 seeds, full-batch Adam, no weight decay)

![results](results/toyworld.png)

Params needed for 95% recall (interpolated), vs. ideal = bits / 2 (2 bits/param):

| world | naive bits | true K | P95 | P95 / (K/2) | share of possible structural gain captured* |
|---|---|---|---|---|---|
| random R=1 | 4608 | 4608 | 3014 | 1.31 | – |
| matching R=1 | 4608 | 1935 | 2446 | 2.53 | ~33% |
| village R=1 | 4608 | 4508 | 3037 | 1.35 | – (no structure to gain) |
| random R=2 | 9216 | 9216 | 5315 | 1.15 | – |
| village R=2 | 9216 | 7068 | 5217 | 1.48 | ~8% |
| random R=4 | 18432 | 18432 | 8976 | 0.97 | – |
| village R=4 | 18432 | 12188 | 7403 | 1.21 | ~51% |

\* (P_random − P_structured) / (P_random − overhead_random · K/2).

- Random facts: storage density approaches ~2 bits/param (2.06 at R=4), matching Allen-Zhu & Li.
- Structure (symmetry, shared villages) is exploited only partially; the gain grows with reuse R,
  as the MDL break-even argument predicts. Matching-world gains are seed-dependent.
- Oversized models memorise in ~100-250 full passes; near capacity it takes 1000-6000.

## Weight-decay test (AdamW, wd = 0.1 and 1.0, 8000 full-batch steps, random control at each wd)

![weight decay](results/weight_decay.png)

| world | wd | P95 | P95 random control | gain captured |
|---|---|---|---|---|
| matching R=1 | 0 / 0.1 / 1.0 | 2446 / 2725 / 4108 | 3014 / 4059 / 7081 | 33% / 57% / 72% |
| village R=2 | 0 / 0.1 / 1.0 | 5217 / 5638 / – | 5315 / 5648 / – | 8% / 1% / not bracketed |
| village R=4 | 0 / 0.1 / 1.0 | 7403 / 8949 / 21031 | 8976 / 9549 / 24028 | 52% / 19% / 37% |

- Weight decay is a large capacity tax: random facts need 2.3x more params at wd = 1 (~0.6-1 bit/param).
- Relative to its own control, weight decay makes the model exploit the *symmetry* more (33% -> 72%, and
  consistent across seeds), but in absolute params it is still worse than no weight decay.
- It does *not* help with the shared *village* latent (noisy, non-monotonic).
- Caveat: runs are capped at 8000 steps; slower grokking-style compression is not tested.

## Latent-slot test: learned codebook vs. spectral clustering vs. oracle (wd 0)

![codebook](results/codebook.png)

A shared 16-code slot `e'_x = e_x + a_x V` with assignments `a_x` either learned (`cb`, `cb_ent` with one-hot
entropy pressure), fixed from spectral clustering of the fact graph (`spectral`, unsupervised: top-16
eigenvectors of the normalised adjacency + k-means), or fixed to the true villages (`oracle`).
Fixed-code variants are charged 512 x 4 bits of labels (= 1024 param-equivalents).

| village world | plain | learned codebook | + one-hot pressure | spectral codes | oracle codes |
|---|---|---|---|---|---|
| R=2: P95 (incl. labels) | 5217 | 5441 | 5264 | **4286** (3262 w/o labels) | 4234 |
| R=2: P95 / (K/2) | 1.48 | 1.54 | 1.49 | **1.21** | 1.20 |
| R=4: P95 (incl. labels) | 7403 | 7598 | 7591 | **6561** (5537 w/o labels) | 6658 |
| R=4: P95 / (K/2) | 1.21 | 1.25 | 1.25 | **1.08** | 1.09 |
| village recovery NMI (chance 0.09) | – | 0.10 / 0.23 | 0.10 / 0.22 | **1.00** | 1.00 |

- A learnable latent slot does not help: gradient descent does not discover the villages (NMI ~ chance).
- Spectral clustering of the fact graph recovers the villages exactly and matches the oracle; with it the
  structured worlds cost about the same overhead over K/2 as random facts do, i.e. the structure is used.
- Spectral codes also help the *random* control a bit (R=4: 8976 -> 7768): a finite random graph has real
  spectral communities, which carry some information about its edges.

## Zipf village world (degree-corrected SBM): where does the spectral pre-step pay off?

`zipfworld.py`: 32 hidden villages with Zipf sizes (128 down to 4), Zipf name popularity (1-8 facts per
name, P(r) ~ r^-1.5), 20% noise facts pointing outside the village. Variants: plain, spectral codes
(top-32 eigenvectors of the normalised fact graph + k-means; k = 32 given), oracle codes.
16 seeds (0-3 in the container, 4-15 on a 16-core workstation), widths d = 4..24.
Village evidence = within-village facts in the data. Chance-level best-match Jaccard ~ 0.075.

![zipf](results/zipf.png)

| evidence (facts) | ~2.5 | ~6 | ~11 | ~22 | ~43 | ~95 | ~240 |
|---|---|---|---|---|---|---|---|
| spectral recovery (Jaccard) | 0.14 | 0.41 | 0.51 | 0.67 | 0.72 | 0.69 | 0.42 |
| plain-transformer embeddings, d=24 | 0.06 | 0.08 | 0.09 | 0.11 | 0.10 | 0.08 | 0.07 |
| recall gain, spectral codes, d=6 | +0.17 | +0.23 | +0.31 | +0.30 | +0.28 | +0.24 | +0.17 |

Overall recall at d = 4 / 6 / 8: plain 0.14 / 0.58 / 0.98, spectral 0.20 / 0.82 / 1.00, oracle 0.20 / 0.84 / 1.00.

- Gradient descent never forms the villages in its embeddings (at chance at every width 4-24, even for
  villages backed by ~240 facts): it memorises facts individually.
- Spectral clustering recovers most villages and its codes are almost as good as the oracle.
- The gain exists only near the capacity threshold (d = 4-6); once the model can memorise everything
  (d >= 8) there is nothing left to gain on training-set recall.
- Spectral recovery falls off for the lowest-evidence villages (detectability) and for the largest
  ones (k-means with fixed k splits them).
- Caveat: this measures memorisation only (no held-out facts); the embedding probe is linear k-means.

### Why spectral recovery drops for the biggest villages (`spectral_diag.py`, `spectral_diag_plot.py`)

Not a bug and not a training issue (the clustering involves no training). It is the clustering method.

![spectral diagnosis](results/spectral_diag.png)

- "Evidence" grows with village size, but evidence *per member* does not: every member has ~2.3 own facts,
  80% inside, so the internal subgraph of a village of n members is a sparse random graph with mean
  degree c_in ~ 3.6 whatever n is. A big village is a big, sparse random graph.
- Normalised-adjacency clustering with k = 32 cuts such a graph into pure fragments: for 80+ villages,
  purity 0.95 but completeness 0.28, spread over ~22 clusters. In random-walk terms a village is a set
  the walk leaves with probability ~0.2 per step (eigenvalue ~0.8). Inside a sparse random graph
  there are sub-cuts (dangling trees, weakly linked halves) that are just as hard to leave, and the
  Kesten-McKay bulk edge 2 sqrt(c-1)/c ~ 0.9 lies above 0.8, so k eigenvectors are spent on those.
  Small villages go the other way: they are lumped together (purity 0.39 at size 4-5).
- Louvain modularity (resolutions 1-3) shows the same over-splitting: sparse random graphs have
  high-modularity partitions from fluctuations alone.
- Bethe Hessian H(r) = (r^2 - 1) I - r A + D (Saade, Krzakala, Zdeborova 2014): k is estimated from the
  negative eigenvalues (~11 here, true 32). It tracks the non-backtracking spectrum, which dangling trees
  do not fool, and it fixes the big villages (Jaccard 0.66 at 80+). It merges the small ones, though:
  about 11 of the 32 villages are above the detectability threshold.
- The recursive Bethe Hessian (re-split each part while its subgraph still shows structure) finds ~14
  clusters and does better on mid-size villages.

| village size | 4-5 | 6-9 | 10-19 | 20-39 | 40-79 | 80+ |
|---|---|---|---|---|---|---|
| normalised adjacency, k=32 | 0.37 | 0.51 | 0.66 | 0.66 | 0.66 | 0.28 |
| Bethe Hessian, k est. | 0.07 | 0.16 | 0.37 | 0.43 | 0.67 | 0.66 |
| recursive Bethe Hessian | 0.10 | 0.27 | 0.50 | 0.51 | 0.67 | 0.66 |

## Held-out generalisation (`heldout.py`, 4000 full-batch Adam steps, 12 seeds)

20% of the Zipf-world facts are held out; clusterings are computed on the training facts only.
Metric: probability mass the model puts on x's true village for held-out in-village facts
(chance 0.107, Bayes predictor that knows the villages 0.8). All models memorise the training set.
5 variants x 4 widths x 12 seeds; oracle runs in the container, the rest on the workstation.

| d | plain | plain + wd 0.1 | spectral codes (k=32) | Bethe codes (k~10) | oracle codes |
|---|---|---|---|---|---|
| 8 | 0.13 | 0.13 | 0.33 | 0.30 | 0.38 |
| 16 | 0.18 | 0.19 | 0.39 | 0.36 | 0.45 |
| 32 | 0.27 | 0.27 | 0.46 | 0.41 | 0.52 |
| 64 | 0.40 | 0.37 (best 0.48) | 0.55 | 0.52 | 0.63 |

Standard errors 0.01-0.02. Held-out NLL improves with width (41 -> 10 nats at d = 8 -> 64) but stays
worse than chance (ln 512 = 6.2): every model is overconfident on unseen facts.

- The plain model does generalise, but only when overparameterised.
- Spectral codes at d = 8 beat the plain model at d = 64.
- Spectral (k=32) codes beat Bethe codes although Bethe recovers the large villages better: a pure
  fragment of a village is still a good code, while merging small villages spreads mass outside.
- The scaling study (`heldout_scale.py`) asks whether the plain-vs-code gap closes with width and steps.

## Scaling study: does the latent-prior advantage vanish with width? (`heldout_scale.py`, `scale_plot.py`)

Same held-out setup as above, extended to 16k full-batch Adam steps (lr 3e-3), d = 8..512, 6 seeds per point
(4 at d=256, 1–2 at d=512), plus an lr sweep, 64k-step extensions and a data-scaling sweep.
That is 190+ runs: a 16-core workstation (14 cores used) for d ≤ 256 and the container for d = 512 and data scaling.
Summaries: `results/scale/summary_workstation.json` and `results/scale/summary_container.json`.
Figure: `results/scale.png`.

**Metric caveat.** Large models peak early (often by step 250–1000) and then decay, sometimes through late Adam loss spikes at near-zero train loss.
Base d256 s2, base d512 s0 and oracle d512 s0 all show such spikes.
The headline number is therefore the per-run **best held-out mass over checkpoints ≤ 16k**.
This is selected on the test set, so it is an optimistic early-stopping bound.
The late median (12k–16k) is also reported.

Held-out mass on the true village, best ≤ 16k steps (chance 0.107, Bayes 0.8):

| d | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|
| plain | .17 | .23 | .27 | .40 | .53 | .60 | .58 (2 seeds) |
| plain + wd 0.1 | .15 | .41 | .50 | .52 | .54 | .63 | – |
| spectral codes | .40 | .48 | .49 | .58 | .64 | .70 | .70 (1) |
| oracle codes | .48 | .52 | .55 | .65 | .73 | .76 | .75 (1) |
| oracle − plain | .31 | .29 | .29 | .26 | .20 | .16 | .18 |

**Width: is it a power law or a plateau?** Fit the excess over Bayes, 0.8 − mass, against d for d ≥ 32:

| model | power-law exponent a | χ²/dof | plateau c in c + A·d^−a |
|---|---|---|---|
| plain | 0.41 | 13/3 | 0.15 ± 0.04 (χ² 7.4/2) |
| spec | 0.48 | 0.5/3 | 0.01 ± 0.09 |
| oracle | 0.81 | 1.3/3 | 0.00 ± 0.04 |

- The plain model's d = 512 point is no better than d = 256, which pulls the fit towards a plateau near 0.65 held-out mass.
- The d = 512 point has 2 seeds and a late instability, so this is suggestive, not decisive.
- Taken at face value, the excess decays roughly as d^−0.4 for plain and d^−0.8 for oracle.
- Since params ∝ d², the plain model's excess scales as about N^−0.2 in parameters.
- To match oracle-at-256, plain would need d of order 10⁴, i.e. about 10³× the parameters.
- The gap closes in absolute terms (0.31 → 0.16), but slowly. Width is a poor substitute for the latent prior.

**Learning rate is not the explanation.** Lowering lr to 1e-3 or 3e-4 makes held-out mass worse at every width; for example, plain d=256 at 8k steps gives 0.59 (lr 3e-3), 0.57 (1e-3) and 0.49 (3e-4). The only exception is oracle d=256, where lr 1e-3 slightly helps (0.77 vs 0.76).

**Data per entity closes the gap much faster.** Multiply facts per name by F, keeping villages and popularity fixed. At d=128 (best ≤ 4k steps):

| | F=1 | F=2 | F=4 | F=8 |
|---|---|---|---|---|
| plain | .53 | .60 | .66 | .69 |
| oracle | .73 | .75 | .76 | .77 |
| gap | .20 | .15 | .09 | .07 |

- The plain excess falls as about F^−0.45; per log-parameter, width achieved only about −0.2.
- The prior is worth a lot when evidence per entity is scarce, which is the Zipf tail. Its value is spent once the data is plentiful.

**Calibration gets worse with width.**
- The proper score (village log loss at the best-mass checkpoint) is U-shaped in d.
  - Plain: 2.5 nats (d=16) → 1.56 (d=128) → 1.87 (d=256). Bayes is 0.50.
  - Oracle: 1.13 (d=128) → 1.37 (d=256).
- Wider models put mass on the right village more often, but are confidently wrong elsewhere.
- Smaller lr helps calibration (oracle d=256 at lr 3e-4: vll 0.74–1.09) while hurting mass.

**Longer training (64k steps, d = 32/64).** Small models keep improving slowly: plain d32 goes from 0.26 at 16k to 0.34 at 64k, and spec d32 from 0.41 to 0.56. This grokking-like drift comes on top of the width trend. Weight decay produces the same effect earlier: plain + wd at d=16 reaches 0.42 at 16k versus 0.21 at 4k.

**Reading for LLMs.**
- Width (parameters at fixed data) buys generalisation to unseen facts about an entity only slowly, with exponent about 0.2 in N. Here it may saturate at about 0.6 held-out mass in this optimiser regime.
- A good latent prior (which village an entity belongs to) gives a model the same held-out performance as a roughly 10³× larger one without it.
- The prior's advantage is largest in the data-poor tail and fades as facts per entity grow.
- Long-tail entities are where structured priors (retrieval, memory layers, explicit entity typing) should pay off, and where "just scale" is least efficient.

## TinyStories: does the class-prior effect survive real text? (`tinystories/`)

Same question as above, but on real text. The mapping is word ↔ entity, training count n_w ↔ facts per entity, and word class ↔ village. A class bigram model is a DC-SBM on the vocabulary graph. Brown's identity, (1/N) log L = I(C₁;C₂) − H(W), makes "class prior" the natural latent structure.

- **Data** (`ts_prep.py`):
  - TinyStories, lower-cased word tokenizer, V = 4096 (covers 99.5 % of tokens), `<eos>` per story.
  - Training subsets S ∈ {1M, 4M, 16M} tokens. Test set: 4M tokens from the validation split.
- **Classes**, K = 64:
  - Build left/right PPMI context features (α = 0.75), do a rank-100 eigendecomposition, row-normalize, then k-means.
  - *oracle* uses classes computed on the full 525M-token corpus.
  - *spec* uses classes computed on the training subset only (NMI to oracle: 0.54 / 0.67 / 0.77).
  - Unseen words get a shared extra class.
- **Model** (`ts_train.py`, `ts_modal.py`):
  - 2-layer pre-LN transformer, context 128, tied embeddings.
  - The class variants use e_w = E_w + C_{c(w)} on input and output.
  - d ∈ {8,…,128}, i.e. 35k → 0.94M params. Class codes add 65·d params.
  - AdamW, lr 2e-3, wd 0.1, batch 64×128, ≤ 6000 steps, early stopping on validation.
  - 3 seeds, 135 runs on Modal L4s.
- **Metric**: test NLL bucketed by the training count of the *input* word (and separately of the *target* word); paired per-seed gaps plain − oracle. Results are in `tinystories/results/ts_results_tiny.json` (per-run, per-bucket sums), the figure is `tinystories/results/ts_results.png`, and `ts_analyze.py` reproduces both.

Overall test loss (nats/token, mean of 3 seeds), plain / spec / oracle:

| S | d=8 | d=16 | d=32 | d=64 | d=128 |
|---|---|---|---|---|---|
| 1M | 4.073 / 4.051 / 4.039 | 3.535 / 3.527 / 3.522 | 3.018 / 3.004 / 3.000 | 2.700 / 2.695 / 2.698 | 2.648 / 2.644 / 2.623 |
| 4M | 4.047 / 4.011 / 4.006 | 3.489 / 3.450 / 3.473 | 2.945 / 2.920 / 2.928 | 2.546 / 2.524 / 2.530 | 2.281 / 2.265 / 2.267 |
| 16M | 4.040 / 4.006 / 3.999 | 3.479 / 3.438 / 3.464 | 2.932 / 2.915 / 2.911 | 2.514 / 2.476 / 2.496 | 2.222 / 2.204 / 2.209 |

Gap plain − oracle by training count of the input word (S = 1M, d = 128):

| count | 0 | 1 | 2–3 | 4–9 | 10–31 | 32–99 | 100–999 | 1000+ |
|---|---|---|---|---|---|---|---|---|
| gap (nats) | 0.98 | 0.10 | 0.23 | 0.12 | 0.059 | 0.040 | 0.020 | 0.022 |
| test tokens | 2.4k | 1.2k | 4.9k | 23k | 97k | 194k | 687k | 3.0M |

Findings:

1. **The averaged gap is small, but it sits in the Zipf tail.**
   - Averaged over tokens, the prior gains only 0.01–0.04 nats.
   - Per word it is large for rare words: about 1 nat for words never seen in training, and 0.1–0.2 nats for words seen 1–9 times.
   - The token average hides this because 75–95 % of test tokens are words seen ≥ 1000 times.
2. **Collapse in facts per word.**
   - Plotted against n (the training count of the word), the gap curves for all three corpus sizes S fall on one curve (panel c).
   - The fitted exponent in gap ∝ n^−b is b ≈ 0.2–0.5 (input buckets with ≥ 1000 test tokens): roughly n^−1/2.
   - This is shallower than the 1/n of the Gaussian shrinkage estimate Δ(n) = σ⁴/(n(σ²+nτ²)).
3. **Width does not close the gap.**
   - From d = 16 to d = 128 (12× params), the rare-word gap at S = 1M stays at 0.07–0.14 nats.
   - The gap for frequent words (≥ 100) stays at about 0.01–0.02 nats.
   - Same picture as the toy world: width removes bias, not the per-word estimation variance, which only more occurrences or pooling across a class reduce.
4. **Unseen targets.**
   - For target words with count 0 at d ≥ 32, the oracle is 1–2 nats better (zero-shot via the class code).
   - For rare targets, the class mass on the correct next-word class is higher with the prior (S = 1M, d = 128, count 4–9: 0.155 vs 0.136). For frequent targets it is identical.
5. **Classes from the training subset are enough.** spec ≈ oracle, and spec is slightly better at 4M/16M. One exception: spec is much worse on count-0 *input* words, because its shared "unseen" class learns "never occurs". A zero code for unseen words would fix this.

Caveats:

- Almost all runs were still improving at 6000 steps (best step ≈ final step), except S = 1M, d = 128, which overfits after about 2000 steps. So absolute losses are under-trained. The paired gaps are the robust quantity.
- At S = 16M the rare buckets are essentially empty (0–26 test tokens below count 10), so the rare-word rows for 16M in `ts_analyze.py` are noise.

### Trained to convergence, and the prior's data multiplier k (`ts_kfactor.py`, `results/conv/`)

The sweep was re-run with early stopping as the only limit: up to 60k steps, patience 3000. Each run also logs per-word test statistics and saves its best parameters. The sweep was stopped once widths 16–128 were essentially complete. Missing runs: all of d=8, one plain seed at d=16, S=1M, and spec seed 2 at d=64 for S=1M and S=16M.

Converged test loss, plain / spec / oracle:

| S | d=16 | d=32 | d=64 | d=128 |
|---|---|---|---|---|
| 1M | 3.414 / 3.420 / 3.394 | 2.928 / 2.921 / 2.898 | 2.654 / 2.663 / 2.648 | 2.648 / 2.643 / 2.624 |
| 4M | 3.363 / 3.345 / 3.337 | 2.832 / 2.812 / 2.816 | 2.437 / 2.421 / 2.418 | 2.203 / 2.180 / 2.181 |
| 16M | 3.356 / 3.334 / 3.329 | 2.834 / 2.802 / 2.787 | 2.401 / 2.377 / 2.383 | 2.129 / 2.093 / 2.092 |

Most runs stopped on their own after 20–45k steps. At S=1M, d=128 stops after about 2k steps.

**The n^-1/2 law is not an undertraining artefact.** Refitting the collapse gap ∝ n^-b on the converged runs gives b = 0.2–0.48 by input word and 0.1–0.3 by target word. The 6000-step runs gave 0.2–0.5. Convergence did not steepen the law towards the 1/n of the shrinkage estimate. The gap on frequent words (≥100) also survives, and grows at 16M: 0.018–0.047 nats, against 0.013–0.040 at 6000 steps.

**Data multiplier k.** The subsets are nested, so a fixed word is seen n_w(S) ∝ S times. The plain model's loss on a fixed word set, measured at S = 1, 4, 16M, is that set's learning curve. k is defined by L_plain(W, kS) = L_prior(W, S).
- **Word sets:** binned by full-corpus frequency, so they are the same words at every S and there is no regression-to-the-mean selection.
- **Interpolation:** linear in log S. This slightly overestimates k; a synthetic check with true k = 3 returns 3.2.

k of the oracle prior by input word, at S = 4M (`results/conv/k_tables.txt` has all tables):

| d | rare (e = 2–8 per 1M) | mid (8–512) | frequent (>512) |
|---|---|---|---|
| 64 | 2.6–3.6 | 2.0–3.0 | 1.6–2.4 |
| 128 | 1.5–2.0 | 1.4–1.6 | 1.2–1.8 |
| 16, 32 | mostly >4 (not reached) | | |

1. **Where the plain model is data-limited (d ≥ 64), the class prior is a roughly uniform data multiplier of about 1.5–3×.** It is only mildly larger for rare words. In nats, the gap is concentrated in the tail only because rare words also have steeper learning curves (gap exponent ≈ learning-curve exponent). Spectral classes computed on the training subset give about the same k as the oracle (1.2–1.9 at d=128, 1.5–2.2 at d=64).
2. **Where the plain model is capacity-limited (d ≤ 32), more data does not close the gap at all.** Plain d=32 is 2.832 at 4M and 2.834 at 16M, yet the prior still gains 0.047 nats. Measured in parameters, the prior is worth only about 10–15% more width. So the prior is worth a lot of data but few parameters, the same asymmetry as the toy world's F^-0.45 vs N^-0.2.
3. **At S=1M, k is only 1.1–1.4.** There the binding constraint is overfitting a 1M-token set, not per-word statistics.

![k](tinystories/results/conv/k.png)
