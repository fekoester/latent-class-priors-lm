# Controls shrink the word-class claim, sharpen its core

Most of what the toy experiments measure is already known. The largest effect, a 4,097-row exact prefix-word table worth 0.14–0.23 nats/word (our runs), is the detokenization and n-gram-embedding gain that Over-Encoding, Engram, MoWE and the modded-nanogpt bigram hash have already documented at far larger scale. The small extra gain from classes stacked on that table (about 0.017 nats/word, 16 of 18 seed pairs) is Goodman's 2001 class-interpolation residual. The constant multiplier m ≈ 1.24 has the standard form of a small architecture tweak. Two findings are plausibly new and survive the controls. First, a size-matched random-class permutation keeps none of the class code's gain at d=128 (+0.004 vs −0.054 nats/word for train-split classes), which isolates a semantic component of about 0.05–0.06 nats/word that does not shrink with width and that concentrates on rare words. Second, along the data axis the 64-row shared class code beats the 4,097-row exact table at 1M training words and loses by about 2× from 4M words on. This is a Goodman-style crossover inside one neural model, and no paper we found measures one. A third finding supports both: measured in plain-model-equivalent parameters, each class-code parameter is worth 7–15 dense parameters, against 0.4–0.7 for each exact-table parameter. All of this rests on 2-layer models of at most 6.6M parameters with a 512-piece BPE, 3 seeds and untuned hyperparameters, and Gundlach et al. show that such architecture multipliers do not reliably carry across scale. The result is publishable now as a controlled workshop paper (ICLR 2027 workshops, suggested deadline 1 Feb 2027). It becomes a TMLR or BabyLM 2027 paper once a short list of cheap experiments is run: a depth and vocabulary sweep, learning-rate tuning, a regularized exact table, a COUNT-style statistics baseline, and more seeds.

## Nine tenths of the best arm's gain is word identity the field already owns

The setup adds a code to the token embedding,

$$e_t = E[x_t] + C\big[\kappa(\pi_t)\big] \;(+\,X[\pi_t]),$$

where π_t is the causal prefix word spelled by the current word's pieces so far, κ maps it to one of K = 64 classes built from training-split bigram statistics, and X is an optional exact table with one row per word type (4,097 rows). The arms are: plain; `in` (C only); `inrand` (C with a random, size-preserving permutation of class membership); `inexact` (X only); and `inexcls` (X + C). At 16M training words, all in nats/word with paired-seed deltas against plain (our runs):

| Arm | Rows | Params d64 / d128 | Δ d64 | Δ d128 |
|---|---|---|---|---|
| plain | – | 141k / 478k | 0 | 0 |
| in (oracle classes) | 64 | 145k / 486k | −0.077 | −0.058 |
| intrain (train-split classes) | 64 | same | −0.091 | −0.054 |
| inrand (random classes) | 64 | same | −0.044 | +0.004 |
| plain d144 | – | – / 593k | – | −0.042 |
| inexact | 4,097 | 403k / 1,002k | −0.228 | −0.138 |
| inexcls | 4,161 | 407k / 1,010k | −0.251 | −0.150 |

The exact table dominates: it gives 2.4–3× the class code's gain. This is the effect the 2025–2026 lookup-table literature is built on. Over-Encoding finds that a duplicate exact *unigram* table adds nothing (its "1-gram only" row equals the baseline at 2.714), while hashed 2- and 3-gram tables lower loss log-linearly in table size, letting a 400M model match a 1B baseline ([Huang et al., ICML 2025](https://arxiv.org/html/2501.16975v2)). Our prefix-word table is not a unigram table in that sense, because the key spans up to several of the 512 pieces; it behaves as a variable-order within-word n-gram, which is exactly the family Over-Encoding and Engram show to help. MoWE routes on the whole-word identity found by a causal longest-match lookup and calls whole-word routing "a strong inductive bias" ([dos Santos et al., NAACL 2024](https://arxiv.org/pdf/2311.10768)). The speedrun's record #62 added an XOR-hashed bigram table of 251,520 rows and cut steps from 1765 to 1600 ([record README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-01-19_BigramHashEmbedding/README.md)); by record #92 the hashed bigram+trigram table had 84.6M rows and its removal costs +35.8 millinats ([ANVIL2 README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-08-30_ANVIL2/README.md)).

Our toy also inflates this effect, for reasons the detokenization literature explains. Busigin & Pinter localize detokenization to the first **6–30% of layers** across 12 models, with attention relaying non-final pieces and the layer-1 MLP composing them ([arXiv 2606.08562](https://arxiv.org/abs/2606.08562)). Engram reports that its early lookup makes layer 5 representationally similar to layer ~12 of the baseline, "effectively deepening" the network ([arXiv 2601.07372](https://arxiv.org/html/2601.07372v2)). A 2-layer model fed 1.39 pieces per word has no spare depth for this, so an input table that hands it the word buys an unusually large amount. The honest reading of our largest number is a *calibration*: the harness reproduces the known identity effect with the expected sign and size ordering. It is not a discovery.

The Goodman residual is also a reproduction. Classes on top of the exact table help in **16 of 18 seed pairs** across 3 data sizes and 2 widths, mean −0.017 nats/word (sign test p ≈ 0.001; our runs). Goodman found that clustered n-gram models are "more robust to poor clusters" when interpolated with an unclustered model, and that the value of clustering falls from about 0.2 to about 0.1 bits/word as training data grows to 284M words ([Goodman 2001](https://arxiv.org/pdf/cs/0108005)). FactorEngram makes the same move in a neural memory: a dictionary of basis vectors shared across n-grams beats dense exact rows at 340M parameters (WikiText perplexity 22.32 → 21.29), though the advantage disappears on WikiText at 1B/120B tokens ([arXiv 2609.35578](https://arxiv.org/pdf/2609.35578)). Our residual is the toy instance of that finding.

### Counting parameters with and without table rows

Effective parameters need care here, because a lookup row costs memory and a gather but no matrix-multiply FLOPs. Define the plain-equivalent size N_eq of any arm by L_plain(N_eq) = L_arm, with N_d its dense (non-table) parameters and R·d its table parameters. Then three numbers are useful:

$$m_{\text{tot}} = \frac{N_{eq}}{N_d + R d},\qquad m_{\text{dense}} = \frac{N_{eq}}{N_d},\qquad w = \frac{N_{eq}-N_d}{R d}.$$

The quantity w is an exchange rate: how many dense parameters one table parameter is worth. Interpolating on the plain width curve (our runs):

| Arm | d | N_eq | m_tot | m_dense | w (dense params per table param) |
|---|---|---|---|---|---|
| inexact | 64 | ~249k | 0.62 | 1.77 | 0.41 |
| inexact | 128 | ~849k | 0.85 | 1.78 | 0.71 |
| inexcls | 64 | ~264k | 0.65 | 1.87 | 0.46 |
| inexcls | 128 | ~890k | 0.88 | 1.86 | 0.77 |
| in | 64 | m ≈ 1.21 | ≈1.18 | 1.21 | ≈7 |
| in | 128 | m ≈ 1.26 | ≈1.24 | 1.26 | ≈15 |

Per total parameter, the exact table is worse than widening (m_tot < 1). Per FLOP, it is a 1.8× multiplier, because the gather is nearly free. This is the same accounting dispute that separates Over-Encoding's "400M matches 1B" (dense parameters) from Engram's iso-parameter framing. The class code is in a different regime: 64 rows recover **34% (d64) and 42% (d128)** of the exact table's gain with 64/4,097 = 1.6% of its rows, which is 22–27× more gain per added parameter (our runs). Note a structural consequence of a constant m: since N_d ∝ d² at fixed depth while the class table has K·d parameters, w = (m−1)N_d/(Kd) grows linearly with d. A fixed number of bits per position becomes worth more dense parameters as the model grows, which is plausible only while those bits stay hard to compute.

## Random classes isolate a 0.05–0.06 nat semantic component

The random-class arm is the control that turns the class code into a scientific claim. It has the same K, the same class sizes, the same table and the same parameter count, and differs from `intrain` only in which words share a row. Decomposing the class gain as G_in = G_rand + G_sem, where G_rand is what any 64-way partition of the prefix word provides and G_sem is the extra from distributional membership (our runs):

| d | G_rand (inrand − plain) | G_sem (intrain − inrand), per seed | mean ± sd | paired t (2 dof) |
|---|---|---|---|---|
| 64 | −0.044 | −0.031 / −0.044 / −0.066 | −0.047 ± 0.018 | 4.6 (p ≈ 0.04) |
| 128 | +0.004 | −0.050 / −0.053 / −0.070 | −0.058 ± 0.011 | 9.3 (p ≈ 0.01) |

The t-values assume seeds are paired by index across arms. The pattern is clean. The random part is a coarse 6-bit hash of word identity: it helps at d=64, where the model struggles to compose words, and vanishes at d=128, where it does not. The semantic part does not shrink between the two widths. The oracle-class version gives the same picture (0.033 and 0.062), and train-split classes match oracle classes (−0.054 vs −0.058 at d128), so the gain is not leakage of held-out statistics. The semantic part is also larger for rarer prefix words (n-weighted regression on log count, t = −3.8 at d128 and −2.9 at d64), which is the direction parameter sharing predicts. Per-word profiles are too noisy to say more (split-half reliability 0.02–0.1).

The principle "semantic grouping beats random grouping at matched cardinality" is old. TIGER's semantic IDs beat cardinality-matched random IDs severalfold in generative recommendation (Sports Recall@5 0.0264 vs 0.007; [Rajput et al., NeurIPS 2023](https://arxiv.org/pdf/2305.05065)). In KD encoding, random compositional word codes nearly match a full embedding for a small PTB LSTM (115.79 vs 114.53) but lose about 20 perplexity points at medium and large sizes ([Chen et al., ICML 2018](https://arxiv.org/pdf/1806.09464)). N-Grammer's 4K-cluster bigram IDs beat raw-ID bigrams by 0.1–0.5 perplexity, but 8K clusters do not, and all runs are single seeds ([Roy et al. 2022](https://arxiv.org/pdf/2207.06366)). The closest precedent is Ollu & Komodakis (Oct 2026): in a ~135M diffusion LM, a frozen uniform random token-to-cluster map "recovers none of the gain" of k-means clusters ([arXiv 2610.08738](https://arxiv.org/html/2610.08738)). Counter-evidence keeps the control from being a foregone conclusion. Jernite et al. found a random hierarchical-softmax tree *better* than one built by clustering FastText embeddings (160 vs 212 perplexity; [ICML 2017](https://arxiv.org/pdf/1610.04658)), and Mei et al. found the semantic-vs-random gap vanishes once other semantic side features are present ([RecSys 2025](https://arxiv.org/html/2507.18800v1)). Classic factored LMs added POS and class factors to the input without any random-factor control ([Alexandrescu & Kirchhoff 2006](https://aclanthology.org/N06-2001.pdf)). Shi et al. show why the control matters: trivial balanced trees matched syntactic parse trees in tree-LSTMs ([EMNLP 2018](https://aclanthology.org/D18-1492/)).

What remains new is the specific, controlled demonstration: an additive input-side distributional word-class embedding in an autoregressive transformer, a permutation control that preserves the class-size distribution exactly, train-split-only classes, two widths showing the identity and semantic parts separating, and a tail-weighted semantic profile. Our control is stricter than most precedents, which match cardinality but not size distribution and rarely report seeds.

One reading needs to be stated carefully, because the exact-table arms constrain it. "Semantic" here means *prediction-relevant information about the prefix word*, not information the model cannot get from identity. If κ partitions context words to fit P(w_{t+1} | κ(π_t)), as Goodman's conditional clusters do, the training cross-entropy of that class-bigram predictor is

$$H\big(W_{t+1}\mid \kappa(\Pi_t)\big) = H(W_{t+1}) - I\big(\kappa(\Pi_t);W_{t+1}\big),$$

so clustering maximizes the mutual information the 6-bit code carries about the next word, and by data processing I(κ(Π);W) ≤ I(Π;W). A random partition carries much less of it. The exact table can, given enough data, carry all of it, and once it is present the class code adds only the 0.013–0.017 nats/word residual. Most of the 0.058 semantic part is therefore information that the identity table also delivers at 16M words. The class code's distinctive contribution is to deliver the *most predictive* 6 bits at 1.6% of the rows. A cheap side calculation makes this quantitative: compute plug-in estimates of I(κ(Π);W), I(κ_rand(Π);W) and I(Π;W) on the training split and check whether the neural gains scale with them.

## Shared classes beat exact rows below about 2M words

The data axis is the result with the least precedent. Paired-seed deltas against plain, in nats/word (our runs):

| S (words) | d | in (64 rows) | inexact (4,097 rows) | inexcls |
|---|---|---|---|---|
| 1M | 64 | **−0.094** | −0.052 | −0.076 |
| 1M | 128 | **−0.044** | +0.072 (hurts) | +0.061 |
| 4M | 64 | −0.100 | −0.197 | **−0.226** |
| 4M | 128 | −0.061 | −0.124 | **−0.126** |
| 16M | 64 | −0.077 | −0.228 | **−0.251** |
| 16M | 128 | −0.058 | −0.138 | **−0.150** |

The class gain is roughly flat in S (0.04–0.10). The exact-table gain grows with data and changes sign at d128: at 1M words that table overfits (train 1.51 vs validation 2.12 nats/piece, early-stopped at 4k steps) and ends worse than plain. The crossover lies between 1M and 4M words at both widths.

Goodman saw the n-gram version: class value halves as data grows, and uninterpolated predictive-cluster models are worse than baseline at the smallest size ([Goodman 2001](https://arxiv.org/pdf/cs/0108005)). Modern lookup papers point the same way only indirectly. MoWE's larger whole-word vocabularies help more "when training for longer" ([arXiv 2311.10768](https://arxiv.org/pdf/2311.10768)). FactorEngram's sharing advantage vanishes on WikiText perplexity at 1B/120B ([arXiv 2609.35578](https://arxiv.org/pdf/2609.35578)). Every lookup-table paper we found trains on at least 3B tokens, more than 100× our largest S, and none sweeps data size for exact versus shared tables. A crossover measured inside one neural model, at fixed architecture with only the tying changed, is therefore new evidence. It also fits BabyLM-scale data budgets directly.

### A bias-variance account predicts where the crossover sits

The natural reading is bias against variance. An exact row for word w is estimated from n_w ≈ p_w·S occurrences. To leading order, each free parameter fitted from n samples costs about 1/(2n) nats of excess loss (the Akaike term). Weighting by frequency, the variance cost of a table summed over all rows that are actually seen is

$$\Delta L_{\text{var}} \approx \sum_w p_w\,\frac{d}{2n_w} = \frac{R_{\text{seen}}\,d}{2S},$$

independent of the Zipf profile, because frequent rows are cheap and rare rows are rarely queried. The class code pays only K·d/(2S), which is negligible, but carries a bias: the information lost by merging, roughly I(Π;W) − I(κ(Π);W). Writing the table's large-data gain as G_∞, the two arms behave as

$$G_{\text{exact}}(S) \approx G_\infty - \frac{R d}{2S},\qquad G_{\text{class}}(S) \approx g_c \;(\text{flat}),\qquad S^* \approx \frac{R d}{2\,(G_\infty - g_c)}.$$

With G_∞ ≈ 0.15 and g_c ≈ 0.055 at d128 (R·d = 524k), this gives S* ≈ 2.8M words and predicts G_exact = −0.11 / 0.08 / 0.13 at 1M / 4M / 16M, against the measured −0.072 / 0.124 / 0.138. At d64 (R·d = 262k, G_∞ ≈ 0.24, g_c ≈ 0.09) it gives S* ≈ 0.9M and predicts 0.11 / 0.21 / 0.23 against 0.052 / 0.197 / 0.228. This is a back-of-envelope with G_∞ chosen by eye, not a fit, and it ignores early stopping, zero-initialized unseen rows and the 1.39 positions per word. Its value is the scaling form. It makes two falsifiable predictions: **S* grows linearly with d at fixed R, and linearly with R at fixed d**. Both can be tested on the existing harness.

The `inexcls` arm is a hierarchical (random-effects) parameterization. The Bayes posterior mean of a word vector under a Gaussian prior centred on its class is

$$\hat e_w = C_{\kappa(w)} + \lambda_w\,(\bar x_w - C_{\kappa(w)}),\qquad \lambda_w = \frac{n_w}{n_w + \sigma^2/\tau^2},$$

which reduces to the class row for rare words and to the exact row for frequent ones. With properly tuned shrinkage, this estimator should dominate both pure arms at every S. Ours does not: at 1M words and d128, `inexcls` (+0.061) is far worse than `in` (−0.044), because nothing in plain SGD with early stopping sets τ². That failure points to the most valuable cheap experiment in this report: an L2 penalty (or dropout) on X, tuned per S. If the regularized hierarchical embedding then beats both pure arms across the whole data axis, the claim upgrades from "a crossover exists" to "class-anchored exact tables with empirical-Bayes shrinkage are the right structure for data-limited LMs". FactorEngram and TN-gram gesture at that idea with learned sharing, but neither has a data axis ([arXiv 2609.35578](https://arxiv.org/pdf/2609.35578); [arXiv 2606.08347](https://arxiv.org/html/2606.08347v1)). The flip side must be stated just as plainly. If a well-regularized exact table matches the class code at 1M words, the crossover was a regularization artefact, and that claim dies.

## The constant multiplier is real at toy scale but standard in form

The multiplier is defined by L_plain(mN) = L_in(N). Across d = 32…512 (45k–6.6M parameters) at 16M words, m = 1.24 / 1.21 / 1.26 / 1.27 / 1.24, and the slope of ln m against ln N is about 0.003 (our runs). For power laws L = E + A N^{−α} in both arms,

$$m(N) = \left(\frac{A_{\text{plain}}}{A_{\text{in}}}\right)^{1/\alpha_p} N^{(\alpha_{\text{in}}-\alpha_p)/\alpha_p},\qquad \frac{d\ln m}{d\ln N} = \frac{\alpha_{\text{in}}-\alpha_p}{\alpha_p},$$

so a slope of 0.003 with α = 0.395 means |Δα| ≈ 0.001. The shared-α fit (E = 1.745, α = 0.395, A_in/A_plain = 0.931) implies m = 0.931^{−1/0.395} ≈ 1.20, slightly below the directly interpolated 1.24, and not counting the class parameters in N inflates m by 0.5–1.7% (our runs). Two consistency checks belong in any write-up. First, a constant m does not mean a constant gain: ΔL ≈ α(L−E) ln m shrinks in proportion to the reducible loss. Second, the fitted law implies a local slope α(L−E) ≈ 0.31 nats per e-fold at d128 (assuming the fit is in nats/word), so a 1.24× plain model should gain about 0.067. The d144 run gains only 0.042. Converting ΔL to m at a single width therefore carries a systematic uncertainty of tens of percent, and only the multi-width interpolation is robust. Real classes still match or beat the 1.24× plain model (2.475/2.480 vs 2.491, about 1–1.5σ; our runs).

The form is standard. "Model improvements only shift the error but do not appear to affect the power-law exponent" dates to Hestness et al. ([arXiv 1712.00409](https://arxiv.org/abs/1712.00409)). The measurement framework of compute-equivalent gains from small-model ablations is Gundlach et al. (NeurIPS 2026), whose key finding is the threat: "Improvements in neural network architecture are not scale invariant", "scale-dependent innovations may appear modest at small scales", and combined gains are sub-multiplicative (7.9× measured vs 21.7× predicted) ([arXiv 2511.21622](https://arxiv.org/html/2511.21622v2)). Lourie et al. argue that small-scale scaling experiments are unreliable mainly through hyperparameter sensitivity, so laws should be fitted on the fully tuned frontier ([arXiv 2608.11859](https://arxiv.org/abs/2608.11859)). Our widths share one untuned recipe. Pearce & Song show that whether embedding parameters are counted bends small-scale fits ([arXiv 2406.12907](https://arxiv.org/abs/2406.12907)), which matters here because embeddings are a large share of a 45k-parameter model. The constant-m sweep is therefore a careful measurement of a known kind of quantity. It is a supporting result, not a headline.

The competing statistics-injection method sets the bar for the multiplier. COUNT adds a parameter-free input embedding, a count-weighted sum of the LM's own unembedding rows for likely next tokens under n-gram histories of orders 1–6. It matches transformers trained with **46–89% more compute** at 60M–1B parameters and is Pareto-optimal against learned hashed n-gram tables ([Magnusson et al., arXiv 2610.20456](https://arxiv.org/pdf/2610.20456)). For a unigram history, COUNT's feature is a soft distributional signature of the context word, and our class code is its hard-clustered, learned-row counterpart. COUNT's multiplier is larger because it injects far more. A reviewer will ask whether a word-level COUNT feature, f_t = Σ_w P̂(w | π_t) U[w], reproduces our 0.054 with zero learned parameters. We have not run that test, and it is cheap.

## What to claim, ranked by novelty times evidence

Scoring novelty and current evidence strength each from 1 to 3:

| Rank | Candidate claim | Our evidence | Closest prior | Novelty | Evidence | Status |
|---|---|---|---|---|---|---|
| 1 | Shared classes beat an exact identity table at 1M words and lose by ~2× from 4M words on, within one neural LM | 3 data sizes × 2 widths × 3 seeds; sign change at d128 | Goodman 2001 (n-gram only); MoWE, FactorEngram (indirect) | 3 | 2 (regularization-dependent, only 3 points) | Lead claim, conditional on the X-regularization test |
| 2 | Size-matched random classes recover none of the gain at d128 and about half at d64; the semantic part persists with width and is tail-weighted | paired t ≈ 9 at d128 (train-split minus random classes; oracle minus random t ≈ 5); train-split classes = oracle | Ollu & Komodakis 2026 (diffusion); N-Grammer; KD codes; TIGER | 2 | 3 | Co-lead; the cleanest result |
| 3 | Parameter efficiency: 64 rows recover 34–42% of a 4,097-row table's gain; exchange rate ≈7–15 vs 0.4–0.7 dense params per table param | Interpolated on 4-point plain curve | COUNT (parameter-free); Over-Encoding log-linear rows | 2 | 2 | Supporting |
| 4 | Constant m ≈ 1.24 over two decades of N, \|Δα\| ≈ 0.001 | 5 widths, one untuned recipe, 2 layers | Hestness 2017; Gundlach 2026 | 1 | 2 | Supporting, with explicit scale caveat |
| 5 | Classes still help on top of exact identity (−0.017, 16/18 pairs) | Sign test p ≈ 0.001 | Goodman 2001; FactorEngram | 1 | 2–3 | Reproduction; cite as consistency |
| 6 | Exact prefix-word table: m_dense ≈ 1.8, m_tot < 1 | Strong, 3 seeds, 3 data sizes | Over-Encoding, Engram, MoWE, speedrun #62/#92 | 1 | 3 | Reproduction; use as calibration |
| 7 | Auxiliary class-prediction loss gives nothing | Earlier runs | Known input/output asymmetry | 0 | 2 | Appendix |

Two framings follow. The paper is not "a new input embedding"; at m ≈ 1.24 it would lose to COUNT's 1.5–1.9× and to the exact table's per-FLOP 1.8×. It is a **controlled decomposition of input-side lookup gains into identity, semantic sharing and their data dependence**, with the word-class code as the probe that the conditional-memory literature lacks. The causal prefix key is a second, quieter asset. LIME's supervised POS/NER tags, copied to every subword, lose most of their accuracy gain under strictly causal re-evaluation (+0.18 / +0.05 / +0.05 pp at 0.5B / 1B / 2B; [arXiv 2512.07522](https://arxiv.org/abs/2512.07522)), while our code is causal by construction.

## Seven threats, each with a cheap test

| Threat | What it would mean | Cheapest experiment | Kill or confirm criterion |
|---|---|---|---|
| **2 layers** | Identity and semantic parts both inflated by missing depth | Depth sweep 2/4/8 layers at d128, S16, arms plain/in/inrand/inexact/inexcls | Detokenization story predicts the inexact and inrand gains shrink with depth; claim 2 survives if intrain − inrand stays ≳ 3σ at 8 layers |
| **512-piece BPE** | Most positions are word continuations; the toy over-weights the n-gram path | Vocabulary sweep 512 / 4k / 16k, scored in nats/word, plus a word-level tokenizer as the limit | At word-level tokens the exact table must go to zero gain (Over-Encoding's 1-gram result), and the class code becomes pure tying; whatever survives there is the sharing effect |
| **3 seeds** | Residual and crossover rest on few pairs | 8 seeds for the four headline contrasts | Residual sd ≈ 0.018 needs ~10 pairs for 3σ at 0.017 (already 18 pooled); the 1M crossover needs ≥5 seeds per cell |
| **Untuned hyperparameters** | m and crossover could be artefacts of a shared LR/warmup ([Lourie et al.](https://arxiv.org/abs/2608.11859)) | LR × {0.5, 1, 2} per width per arm; refit m on the tuned frontier | m stays within its bootstrap CI after tuning |
| **Exact table untuned regularization** | The crossover may only show an under-regularized table | Weight decay or dropout on X swept at S = 1M and 4M; a class-initialized but untied X | Crossover survives if the best-tuned inexact still loses at 1M; empirical-Bayes claim upgrades if the tuned inexcls dominates at all S |
| **Scale dependence** ([Gundlach et al.](https://arxiv.org/html/2511.21622v2)) | Multiplier could drift beyond 6.6M | Add d1024 and a 6-layer d256 point; then 124M FineWeb with the class code on top of the speedrun bigram/trigram hash, 3 seeds per arm (~30 h per run, ~180 h total) | Report m(N) with CIs; treat the 124M point as an out-of-sample test, not a confirmation |
| **COUNT as the explanation** ([arXiv 2610.20456](https://arxiv.org/pdf/2610.20456)) | Gain = statistics injection, tying irrelevant | Parameter-free f_t = Σ_w P̂(w \| π_t) U[w] and its class-level version Σ_w P̂(w \| κ(π_t)) U[w], at S = 1M/4M/16M | If class-level COUNT matches `in`, the claim becomes "compressed statistics suffice"; if `in` beats it, learned tying matters |

Three further cheap tests sharpen the theory rather than defend against reviewers. Extending S to 0.25M and 64M brackets the crossover over 2.5 decades and tests S* ∝ R·d. A K sweep (16 / 64 / 256 / 1,024) maps the bias–variance trade-off along the partition axis, echoing N-Grammer's 4K-vs-8K reversal ([arXiv 2207.06366](https://arxiv.org/pdf/2207.06366)). Plug-in mutual informations for each partition test whether neural gains track I(κ(Π);W). The Miller–Madow bias of the exact-identity estimate, roughly (R−1)(V−1)/(2S) nats, is the same R/(2S) variance term, seen from the statistics side.

## Workshop in February, TMLR or BabyLM by summer

All the natural 2026 deadlines have passed: BabyLM 2026 (direct submissions 15 July 2026), TokShop at COLM 2026 (23 June 2026) and the ICLR 2027 blogpost track (1 Dec 2026) ([BabyLM CfP](https://arxiv.org/html/2602.20092v2); [TokShop](https://www.aclweb.org/portal/content/tokenization-workshop-colm-2026); [ICLR blog posts](https://iclr.cc/Conferences/2027/CallForBlogPosts)). Today is 13 Dec 2026, and the realistic path has four steps.

**Skip ACL 2027 via ARR (4 Jan 2027)** ([ACL 2027 CfP](https://www.aclweb.org/portal/node/14606)). Three weeks is not enough to run the tuning, regularization, depth and vocabulary tests, and a *ACL main-track review will press on scale.

**Mid-December to late January: run the toy-scale tests, then post to arXiv and submit to an ICLR 2027 workshop.** The tests are the depth sweep, vocabulary sweep, LR tuning, X regularization, COUNT baselines and extra seeds, all on the existing harness. The ICLR 2027 workshop call gives a suggested contribution deadline of **1 Feb 2027** and a mandatory notification date of 26 Feb 2027 ([ICLR 2027 Call for Workshops](https://iclr.cc/Conferences/2027/CallForWorkshops)). The accepted workshop list was not available. Check iclr.cc in late December and January for a tokenization, efficient-pretraining or science-of-deep-learning workshop. A 4-page paper on claims 1–3, with the scale limit stated in the title or abstract, fits there.

**February to April: scale out.** Run the 124M class-on-top-of-bigram-hash test and a BabyLM Strict-Small replication. **COLM 2027** is not announced. COLM 2026's full-paper deadline was 31 Mar 2026 ([mldeadlines](https://mldeadlines.com/conference/colm/)), so expect late March 2027. Submit there only if the 124M result is positive.

**Spring to summer 2027: the archival paper.** **TMLR** is rolling. Its main criterion is whether "the claims made in the submission [are] supported by accurate, convincing and clear evidence", and gaps can be closed by reducing claims rather than scaling up ([TMLR acceptance criteria](https://www.jmlr.org/tmlr/acceptance-criteria.html)). That suits a paper that states "constant over 45k–6.6M" and treats 124M as an out-of-sample point. **BabyLM 2027** is not announced. If it repeats 2026's pattern, expect an ARR route around May and direct submissions around mid-July 2027. It is the most natural home for the data-axis result. The 2026 call lists "data-efficient architectures and training techniques" in scope, takes workshop papers without a competition entry, has a Strict-Small track of ≤10M words, and requires checkpoints every 1M words up to 10M ([BabyLM 2026 CfP](https://arxiv.org/html/2602.20092v2)). That checkpoint grid is our S axis. Class induction from the training split alone matches the precedent of the CLIMB entry, which used an unsupervised tagger because supervised taggers were barred ([CLIMB](https://arxiv.org/pdf/2311.08886)).

Main tracks at ICML or NeurIPS 2027 are not realistic without at least two points of 100M parameters or more. Embedding-augmentation papers there trained from hundreds of millions to billions of parameters ([Over-Tokenized, ICML 2025](https://proceedings.mlr.press/v267/huang25bb.html); [Scaling Laws with Vocabulary, NeurIPS 2024](https://arxiv.org/abs/2407.13623v3)).

## Conclusion

The controls changed what the class code is. Before them, it looked like a cheap 24% capacity boost. After them, it is a 6-bit, prediction-optimized summary of word identity, and its worth depends on data in exactly the way a shrinkage estimator's does. It beats raw identity when rows are starved, loses once they are fed, and stays useful on top of identity for rare words. That reframing makes a sharper contribution than the original idea. The 2026 conditional-memory literature argues about whether semantic sharing matters beyond hashed identity, but it trains only at billions of tokens, where the answer is "barely". Our toy shows the regime in which the answer is "yes", with a quantitative crossover scale.

The single most informative next run is the regularized exact table at 1M words. If a tuned X still loses to the class code, the crossover and the empirical-Bayes reading stand, and the paper has a falsifiable scaling law, S* ∝ R·d, to test at BabyLM scale. If tuned X wins, the honest paper shrinks to claim 2, the random-vs-semantic control. That is still a clean, workshop-ready result, but a narrower one.
