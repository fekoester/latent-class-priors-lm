# Input-side n-gram, hash and memory embeddings for transformer LMs, and how they scale (relative to the word-class input embedding idea)

The idea being assessed: e_t = E_token[x_t] + C[class(w)]. class(w) is one of K = 64..512 distributional clusters of whole words. For a multi-token BPE word, the class comes from the causal prefix word spelled so far. Added cost is about K*d parameters (K=512, d=768 gives about 0.39M) and essentially no FLOPs.

Sources were read in full text: arXiv PDFs converted to text, and the modded-nanogpt README, record READMEs and record logs from raw.githubusercontent.com. The GitHub API, and so the PR description pages, could not be reached from this session (access not enabled), so PR content comes from the record README files and the code in the record logs. Dates are given as known.

## N-grammer (Roy, Anil et al., Google Brain, arXiv 2207.06366, 13 Jul 2022)

### Takeaway
N-grammer is the closest prior work. It runs online mini-batch k-means with product quantization (PQ) over the non-contextual input token embeddings: 8 heads, 4K or 8K clusters per head. It forms bigram IDs from (previous cluster, current cluster), hashes them into a 196K–393K-row table, then layer-norms the result and concatenates it to the token embedding at the input. Its clusters are subword-token level, learned jointly, and used only as bigram keys. It has no unigram class embedding, no whole-word clustering and no handling of the word prefix. It includes the only "cluster vs raw-ID hash" ablation found anywhere, and the result is mixed and noisy.

### Cited Findings
**What is clustered:**
- The layer takes "a sequence of uni-gram embeddings" x ∈ R^{l×h×d} (sequence length l, h heads, per-head dim d). A codebook c ∈ R^{k×h×d} is learned with mini-batch k-means. Each position and head is assigned z_{i,j} = argmin_l ||x_{i,j} − c_{l,j}||². Clustering is PQ "over the attention heads", meaning the embedding is split into h sub-vectors, each quantized independently. — [N-grammer §2, §3.1](https://arxiv.org/abs/2207.06366)
- Figure 1 caption: "The input embeddings are clustered into a discrete latent representation using PQ, and n-grams (bi-grams) IDs are computed over it." — [N-grammer](https://arxiv.org/abs/2207.06366)
- These are the token (unigram) embeddings, not contextual hidden states. Because of that, the token→cluster map is a fixed function of token ID. The paper notes that after training one can "cluster the uni-gram vocabulary directly" and cache a token→latent map at O(vk) one-time cost, which gives constant serving overhead (§7). — [N-grammer §7](https://arxiv.org/abs/2207.06366)
- Cluster centres are trained with mini-batch k-means at lr 1e-3, with no EMA or smoothing. — [N-grammer §5.2](https://arxiv.org/abs/2207.06366)

**How cluster IDs are used:**
- Bigram ID: b_i = z_i for i=0, else z_i + k·z_{i−1}, giving a latent bigram space of size k². — [N-grammer §3.2](https://arxiv.org/abs/2207.06366)
- These IDs are hashed per head into a smaller table of v rows with a universal hash: y_{i,j} = B[((r_j b_{i,j} + s_j) mod p_j) mod v, j], with B ∈ R^{v×h×d_b}. — [N-grammer §3.3](https://arxiv.org/abs/2207.06366)
- The motivation is that clustering "map[s] the uni-gram embeddings to share the same code-word embedding based on similarity, thereby allowing us to use a smaller bi-gram embedding table". With a 32K vocab, raw bigrams would give "roughly 1 billion" IDs. — [N-grammer §3.1](https://arxiv.org/abs/2207.06366)
- Only bigram embeddings are added. There is no separate embedding of the unigram cluster ID. (Position 0 uses z_0 alone.) — [N-grammer §3.2–3.4](https://arxiv.org/abs/2207.06366)

**How the embedding is combined, and where:**
- w = [LN(x), LN(y)] ∈ R^{l×h×(d+d_b)}, i.e. separate LayerNorms followed by concatenation along the embedding dimension. This is passed to the rest of the network. — [N-grammer §3.4](https://arxiv.org/abs/2207.06366)
- Placement ablation (C4 perplexity): default (input) 14.79; after layer 1, 14.92; middle, 15.13; end, 15.17. Earlier is better. — [N-grammer Table 2](https://arxiv.org/abs/2207.06366)

**Setup and results:**
- Baseline: 16 layers, 8 heads, d_model 1024, GLU+GELU FFN, RoPE. Trained on C4 for 1M steps at batch 256, seq 1024. Cluster counts k ∈ {4096, 8192}. Bigram dimension is 12.5%–50% of model dim. The n-gram table is trained with Adagrad at lr 0.1. — [N-grammer §4–5](https://arxiv.org/abs/2207.06366)
- Table 1 (C4 test perplexity; params; inference ex/s on TPU-v3):

| Model | Params | PPL |
|---|---|---|
| Transformer | 234M | 15.32 |
| Transformer-L | 284M | 14.70 |
| Primer | 234M | 15.10 |
| Primer-L | 284M | 15.01 |
| N-Grammer, no clustering (raw token-ID bigrams hashed into 196K rows), dim 12.5/25/50% | 246/259/284M | 15.36 / 15.27 / 15.50 |
| N-Grammer, 4K clusters, 196K rows, dim 12.5/25/50% | 251/263/288M | 15.26 / 15.07 / 15.01 |
| N-Grammer, 8K clusters, 196K rows | 255/267/292M | 15.58 / 15.44 / 15.01 |
| N-Grammer, 8K clusters, 393K rows | 267/292/343M | 15.32 / 15.97 / 14.79 |

  — [N-grammer Table 1](https://arxiv.org/abs/2207.06366)
- The best configuration (8K clusters, 393K rows, 50% dim, 343M params) "matches the quality of Transformer-L and Primer-L" (14.79 vs 14.70 vs 15.01) at higher throughput (356.94 vs 331.12 vs 284.40 ex/s). — [N-grammer §4](https://arxiv.org/abs/2207.06366)
- It is about 2× faster in wall clock than Primer to reach the same perplexity: Primer reaches 15.10 at 1M steps (180 TPU-h), and N-Grammer reaches it at 465K steps (90 TPU-h). — [N-grammer §8](https://arxiv.org/abs/2207.06366)
- SuperGLUE average after fine-tuning: N-Grammer 54.80, Transformer 52.13, Transformer-L 55.03, Primer 53.81, Primer-L 49.50. — [N-grammer Table 3](https://arxiv.org/abs/2207.06366)
- The learned clusters are semantically themed. Examples: head 0 cluster 6259 is sports (Baseball, football, hockey…), head 2 cluster 5362 is places and nationalities, and head 2 cluster 8080 / head 4 cluster 6618 are arts and music. Several heads independently learn similar themes. — [N-grammer §10, Table 4](https://arxiv.org/abs/2207.06366)
- There are no scaling-law claims. Only one model size (about 234M base) is tested, and no seeds or error bars are reported. — [N-grammer](https://arxiv.org/abs/2207.06366)

### Inferences
- Cluster vs hash: at matched table size (196K rows), 4K-cluster bigrams beat raw-ID-hashed bigrams at every dimension (15.26/15.07/15.01 vs 15.36/15.27/15.50). 8K clusters at 12.5–25% dim are worse than no clustering. The 15.97 outlier, and single runs with no error bars, mean the evidence for "semantic clustering beats hashing" is weak and noisy.
- Closeness to the class-code idea is high in spirit: learned, similarity-based token clusters shared across related items, injected at the input, at sparse-lookup cost. The differences are concrete:
  - Unit: subword-token clusters vs whole-word clusters with causal-prefix lookup.
  - Order: N-grammer embeds only a cluster bigram; the class code embeds a unigram class.
  - Cluster source: online k-means on the model's own embeddings (8 PQ heads, 4–8K centroids each) vs external distributional clustering with a single K = 64–512.
  - Size: N-grammer adds about 12–109M params; the class code adds about 0.03–0.4M.
  - Combination: LN + concat (which widens the model input) vs plain addition.
- For a single-token word, E_token + C_class(w) is a reparameterization: the token table could absorb any per-token offset. Any gain there must come from optimization or regularization, i.e. gradient sharing across words in a class, which mainly helps rare words. The new information the class code carries is on continuation tokens of multi-token words, where class depends on earlier tokens. N-grammer gets cross-token information only through the bigram.

### Gaps
- The paper does not say whether k-means gradients or centroid updates interact with embedding training beyond "same step". It also does not say how the concatenated width (d+d_b) is reconciled with model width. The parameter counts in Table 1 rise with dim, which suggests the bigram dims are added, not carved out. This is my inference.
- An OpenReview forum exists ([GxjCYmQAody](https://openreview.net/forum?id=GxjCYmQAody)), but openreview.net is blocked from this session, so the reviews and decision were not read. Only arXiv v1 (Jul 2022) exists. No follow-up by the same authors with larger scale was found.
- Semantic Scholar's citation API was also blocked, so the forward citation chain was rebuilt from arXiv searches and from the related-work sections of 2025–2026 papers. COUNT, Engram, OE and FactorEngram all cite N-grammer. None of them reuses its clustering.

## Over-Tokenized Transformer / Over-Encoding (Huang, Zhu, Wu, Zeng, Wang, Min, Zhou, ByteDance Seed; arXiv 2501.16975, v1 28 Jan 2025, ICML 2025)

### Takeaway
Over-Encoding (OE) decouples input and output vocabularies. The input embedding becomes the sum of a 1-gram embedding (full vocab) and exact n-gram IDs (n ≤ 3) mapped by modulo into large tables of m rows, which are low-rank sliced. Loss falls log-linearly in m: L = 2.6754 − 0.0256·log10 m. With m = 12.8M, a 400M model matches a 1B baseline. Keys are exact token n-gram identity (modulo-hashed), with no semantic clustering.

### Cited Findings
- n-gram ID: f(z_1..z_n) = Σ z_i p^{i−1} with p = V, a bijection over V^n. Embedder: h = E[x^(n) mod m], E ∈ R^{m×d} ("tiled matrix parameterization"). — [Huang et al. §3](https://arxiv.org/abs/2501.16975)
- OE input embedding = sum of 1-, 2-, …, n-gram embeddings. The 1-gram uses the original V×d table (kept tied). Each n-gram embedder can be "sliced into k low-rank decomposed embedders" E_i^{m×d/k} followed by a projection W_i ∈ R^{d/k × d_model}. Table sizes are offset (m vs m+2) so the slices hash differently. — [Huang et al. §3](https://arxiv.org/abs/2501.16975)
- The method is injected only at the input (layer 0). Engram later describes OE as "averaging with the vocabulary embedding" and as placed "strictly at the input layer". — [Engram §3.2, §7](https://arxiv.org/abs/2601.07372)
- Scaling law: "L = 2.6754 − 0.0256 × log10 m", from 500B-token runs on OLMoE-1.3B with m from 20K to 12.8M (Fig. 5). Input vocab size is defined as the sum of 1-gram and 2-gram vocab sizes. — [Huang et al. Fig. 5](https://arxiv.org/abs/2501.16975)
- Dense OLMo2 runs (151M, 400M, 1B dense; 400B tokens, 1T for 1B): with OE-12.8M (128× baseline vocab V = 100,278), the 400M model matches the 1B baseline's loss. On OLMo2-1B, convergence speedups are 5.7× on loss, 3.2× on MMLU-Var, 3.0× on HellaSwag, 2.6× on ARC-C and 3.1× on ARC-E. — [Huang et al. Fig. 1, Fig. 4](https://arxiv.org/abs/2501.16975)
- MoE runs: OLMoE-1.3B (260M active) loss goes from 2.554 to 2.472 (−0.082) with 13.1B embedding params, and downstream average from 0.510 to 0.524. OLMoE-7B goes from 2.305 to 2.229 (−0.076) with 26.3B embedding params. — [Huang et al. Table 1](https://arxiv.org/abs/2501.16975)
- Engineering: with m = 10^7 on FSDP, throughput drops by less than 5% with their sharding optimization. Without it, the slowdown is 25% and runs go out of memory above m = 5×10^6. — [Huang et al. §3.3](https://arxiv.org/abs/2501.16975)
- They cite Roy et al. 2022 (N-grammer) as using the same n-gram hashing technique. They acknowledge BLT as concurrent work. — [Huang et al.](https://arxiv.org/abs/2501.16975)

### Inferences
- The slope 0.0256 nats per decade of table size implies about 0.008 nats per doubling. Read at the small end, the class code's K·d budget is tiny, so OE's law gives no reason to expect gains from parameter count alone. Any class-code gain at about 0.4M params would have to come from the semantic structure of the key, not capacity. This framing is useful for the paper.
- Closeness is low to moderate. OE has the same injection point (input, additive) and the same zero-FLOP framing. It differs in key (exact n-gram identity vs semantic word class) and in scale (millions of rows vs ≤512).

### Gaps
- The paper has no test of clustered or normalized n-gram keys.
- Engram's claim that OE "fails to yield meaningful improvements on sparse MoE backbones" conflicts with OE's own Table 1 (−0.08 loss on OLMoE). The disagreement is probably about iso-parameter framing. I note it but have not resolved it.

## DeepSeek Engram: "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs" (Cheng et al., DeepSeek/PKU; arXiv 2601.07372, v1 12 Jan 2026, v2 12 Jul 2026)

### Takeaway
Engram hashes normalized suffix 2- and 3-grams with 8 hash heads per order and concatenates the retrieved vectors. A hidden-state-conditioned scalar gate and a short causal convolution follow, and the result is added to the residual stream at internal layers (2 and 15 in the 27B model), not at the input embedding. Under iso-parameter and iso-FLOPs constraints, loss is U-shaped in the MoE-vs-Engram split, with the optimum at about 20–25% of sparse params going to Engram. Loss is log-linear in memory slots. Its "tokenizer compression" (NFKC + lowercasing, 23% vocab reduction) is a surface-form class map applied before hashing, the nearest thing to "classes" in Engram, and the ablation shows it matters.

### Cited Findings
- Tokenizer compression: a precomputed surjective P: V→V′ "collapses raw token IDs into canonical identifiers based on normalized textual equivalence (using NFKC, lowercasing, etc.)". It gives a 23% effective vocabulary reduction for a 128K tokenizer. The motivation is that tokenizers assign "disjoint IDs to semantically equivalent terms (e.g., Apple vs. ␣apple)". — [Engram §2.2](https://arxiv.org/abs/2601.07372)
- Multi-head hashing: for each order n, K distinct hash heads (multiplicative-XOR) index tables E_{n,k} of prime size M_{n,k}. The final memory vector is the concatenation over n = 2..N and k = 1..K. — [Engram §2.2](https://arxiv.org/abs/2601.07372)
- Context-aware gating: k_t = W_K e_t and v_t = W_V e_t, with α_t = σ(RMSNorm(h_t)ᵀ RMSNorm(k_t)/√d). Output is ṽ_t = α_t v_t. Then Y = SiLU(Conv1D(RMSNorm(Ṽ))) + Ṽ, with kernel 4 and dilation equal to the max n-gram order. Integration is residual: H^(ℓ) ← H^(ℓ) + Y. — [Engram §2.3](https://arxiv.org/abs/2601.07372)
- In the multi-branch (mHC, M=4) backbone, one table and one W_V are shared, and each branch gets its own W_K. — [Engram §2.4](https://arxiv.org/abs/2601.07372)
- Placement: the single-layer sweep finds Layer 2 best (val loss 1.770), better than Layer 1 and worsening deeper. Splitting a 1.6B memory across Layers 2 and 6 gives 1.768. Engram is not placed at layer 0, because the gate needs a contextualized h_t and deeper placement hides host-memory prefetch latency. — [Engram §6.2](https://arxiv.org/abs/2601.07372)
- Ablations at fixed 1.6B memory: removing multi-branch fusion, gating or tokenizer compression causes "the largest regressions". Removing the convolution has only a marginal effect. Adding 4-grams is slightly worse at a fixed budget. — [Engram §6.2](https://arxiv.org/abs/2601.07372)
- U-shaped allocation law: P_sparse = P_tot − P_act, and ρ is the fraction given to MoE experts. Two runs were done: 2e20 FLOPs (P_tot ≈ 5.7B, P_act 568M) and 6e20 FLOPs (P_tot ≈ 9.9B, P_act 993M). Both are U-shaped. At 6e20, loss improves from 1.7248 (ρ=100%) to 1.7109 at ρ ≈ 80% (Δ = 0.0139). The optimum is stable at ρ ≈ 75–80%, and Engram matches pure MoE even at ρ ≈ 40%. — [Engram §3.1](https://arxiv.org/abs/2601.07372)
- Infinite-memory regime: on a 3B-total / 568M-active MoE trained for 100B tokens, memory slots were swept from 2.58×10^5 to 10^7 (up to about 13B params). Loss "follows a strict power law (linear in log-space)". Engram scales better than OverEncoding for the same memory. — [Engram §3.2, Fig. 3](https://arxiv.org/abs/2601.07372)
- Large-scale results (262B tokens, 3.8B active):
  - Engram-27B (5.7B Engram params, routed experts reduced from 72 to 55, ρ = 74.3%) vs iso-param MoE-27B: Pile loss 1.960 → 1.950, val 1.634 → 1.622, MMLU 57.4 → 60.4, BBH 50.9 → 55.9, ARC-C 70.1 → 73.8, HumanEval 37.8 → 40.8.
  - Engram-40B (18.5B Engram) reaches val 1.610 and MMLU 60.6.
  - Configuration: layers 2 and 15, max n = 3, 8 heads, d_mem 1280, embedding Adam LR ×5 with no weight decay, convolution zero-initialized.

  — [Engram §4, Table 1](https://arxiv.org/abs/2601.07372)
- Long context: Multi-Query NIAH 97.0 vs 84.2, Variable Tracking 89.0 vs 77.0. Offloading a 100B-parameter table to host costs less than 3% overhead. — [Engram abstract/§1](https://arxiv.org/abs/2601.07372)
- Engram's related work lists N-grammer as augmenting with "N-gram that are constructed from a discrete latent text representation". It also discusses recommender-system "learned semantic identifiers" (Rajput et al. 2023; Singh et al. 2024) as a related but distinct idea. — [Engram §7](https://arxiv.org/abs/2601.07372)

### Inferences
- Engram's tokenizer compression is the clearest published precedent for collapsing related token IDs before embedding. It is a deterministic, lossy class map on surface form (case and Unicode), not distributional or semantic, and it is used to key n-gram hashes, not as a standalone embedding. The class-code idea extends this direction: semantic classes at word level, used as a unigram additive code.
- Closeness is moderate on motivation (static local-pattern memory, early injection helps) and low on mechanism. Engram uses hashed exact (normalized) n-grams, has gigabyte scale, places memory mid-network, uses gating, and adds non-trivial FLOPs from the W_K/W_V projections and the convolution.

### Gaps
- Exact per-table sizes and the hash constants were not extracted.
- The appendix on vocabulary-projection details (Appendix C) was not read.

## modded-nanogpt hashed bigram embedding (record #62, PR #201), sign trick (record #83, PR #299), bigram+trigram table (record #92, PR #360)

### Takeaway
The speedrun bigram hash keys on exact (prev, curr) token IDs. The hash is XOR of two multiplied IDs, mod about 5–15×V rows, in a zero-initialized table. The embedding is added to the residual stream at every layer through learned per-layer scalars. At introduction it was worth about 5.1 s of a 104.9 s run, with 165 fewer steps. Later it was scaled to an 84.6M-row bigram+trigram table (about 65B params), which removal-ablates to about 36 millinats of val loss. Its parameter count is about 70–500× larger than K·d for the class code, even at the smallest stock setting.

### Cited Findings
- Record #62, "Bigram Hash Embedding", 01/19/26, @classiclarryd: 1.655 min, down from #61 at 1.748 min. The record README says "Bigram Hash Embedding (-5.1s)" out of −5.6 s total, with steps reduced from 1765 to 1600. Mean val loss over 6 runs is 3.2776 (target 3.28, p=0.0025), and mean time is 98.43 s. — [README](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md); [record README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-01-19_BigramHashEmbedding/README.md)
- Mechanism at #62:
  - `bigram_vocab_size = 5 * vocab_size` (251,520 rows), each row model_dim wide. Hash: `x[1:] = (36313*x[1:] XOR 27191*x[:-1]) % (bigram_vocab_size-1)`, with position 0 mapped to a reserved row. BOS is not masked.
  - Table is zero-initialized. Forward: `x = x + x0_lambdas[i]*x0 + bigram_lambdas[i]*x0_bigram` before every block, with bigram_lambdas initialized to 0.1.
  - The author says the idea came from Engram and from Svenstrup et al. 2017 hash embeddings. "More advanced ways to integrate the hashed embeddings with gating, trigrams, and multiple hashes" were tried, and "very simple direct addition to the residual stream outperformed by a decent margin."

  — [record README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-01-19_BigramHashEmbedding/README.md)
- Follow-ups: #68 "Move bigram hash to GPU" (01/31/26) and #71 "Sparse bigram gradient comms" (02/06/26). — [README](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md)
- Record #83, "Sign Trick on Bigram Embed", 05/20/26, @TrianX, PR #299: 1.328 min, down from 1.353 min at #82. The record-level gain is about 1.5 s; the PR text was not readable from here. — [README](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md)
- Code at #83:
  - `bigram_vocab_size = 50304*15` (754,560 rows), `bigram_dim = 192`, so the table is about 145M params.
  - Sign table: `bigram_sign_table = randn(8192, 192).sign()`, a fixed buffer. `sign_idx = (x[t-1] ^ x[t]) % 8192`, and `x0_bigram = bigram_embed(hash) * signs`. The comment reads "Use sign-trick to better compress multiple bigrams into a shared bigram embedding row" ("values ~500-15000 gave similar results").
  - The embedding is injected into the first 192 residual dims before layer 0 and again at each layer with per-layer lambdas (init 0.05).
  - Optimizer: Adam with lr_mul 75, betas (0.75, 0.95), wd_mul 5, sparse comms.

  — [record #83 log/code](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-05-20_BigramsSignTrick/pr299/0cf91274-eda8-49cd-9a97-9369f730f271.txt)
- Record #92, "ANVIL2", 08/30/26, @DevenPzak, PR #360: 0.665 min, down from 1.126 min at #91. It bundles many changes, including "84.6M-row hashed n-gram table". — [README](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md)
- Table details at #92:
  - Record #89 had 377,280 bigram rows (50304·15//2). ANVIL2 has 84,602,880 rows (224× more) at dim 768, with two channels: a bigram hash and a trigram hash over x[t−2], x[t−1], x[t].
  - The table is sharded one eighth per rank (15.13 GiB per rank) behind a row cache, with row-compacted Adam.
  - Total ≈ 65.3B params, of which more than 99% is the table. The transformer is GPT-2-small class.

  — [ANVIL2 record README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-08-30_ANVIL2/README.md)
- Removal ablation at #92: "n-gram table (84.6M hashed, sparse)" has wall Δ +1.19 s and val Δ +35.8 millinats, which converts to +7.05 s of the record's 33.98 s total gain at about 164 ms per millinat. — [ANVIL2 README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-08-30_ANVIL2/README.md)

### Inferences
- The planned "equal added parameters" comparison needs care. At K·d (K ≤ 512, d = 768, so ≤0.39M params), a bigram hash table has only K rows. Each row then aggregates roughly (number of observed bigrams)/K bigrams at random. Such a baseline is a random-bigram-class embedding, far below the stock settings: 251K rows at #62, 377K–755K rows at #83/#89, 84.6M at #92.
- Good controls would be:
  - a random word→class assignment with the same K, to isolate distributional semantics from mere parameter sharing;
  - a token-level k-means class, i.e. N-grammer-unigram, to isolate word level from token level;
  - the class code added on top of the stock bigram hash, to test complementarity. This is the practically relevant question for the speedrun.
- The sign trick is relevant: when a row is shared by colliding keys, random ±1 masks let them partly decorrelate. A class code by design wants sharing within a class, so the sign trick is probably not wanted for it. That is a testable contrast.
- The speedrun also has a "Smear" module (1-token look-back on token embeddings, record #34, 09/18/25), the bigram hash and value embeddings. These already give the model previous-token identity at layer 0. The class code's unique information is therefore (a) semantic sharing and (b) word-prefix information beyond one token back, for words of 3 or more tokens.
- The #92 removal delta (about 36 millinats for 84.6M vs 377K rows, ×224) is consistent in magnitude with OE's 0.0256 nats per decade. 2.35 decades would predict about 60 millinats, but the backbones and optimizers differ, so this is a loose cross-check only.

### Additional findings from the PR discussion pages (fetched via the web; the GitHub API stayed blocked)
**PR #201 discussion:**
- ClassicLarry tried "more advanced ways to integrate the hashed embeddings with gating, trigrams, and multiple hashes". Plain residual addition beat them "by a decent margin". He later clarified that only his particular implementations failed, not the ideas themselves.
- Reviewers called a 5% improvement "big" at that stage.
- There is no mention of clustering, word-level, semantic or N-grammer-style ideas.

— [PR #201](https://github.com/KellerJordan/modded-nanogpt/pull/201)

**PR #299 (sign trick), by trianxy, merged 5 Jun 2026:**
- Basis: the hashing trick of Chen et al. 2015. Each bigram j gets a fixed random ±1 vector s_j, and the stored row is multiplied by s_j, so colliding bigrams' cross-terms (s_i·s_j) roughly cancel. Sylvester-Hadamard signs gave similar results.
- The table was also reshaped from (5V, 768) to (15V, 192). The author reports that cutting bigram_dim by 2–8× while growing rows "did not hurt".
- Author's estimate: about 0.5 s for the sign trick plus about 0.5 s for the reshape. Measured: train time 85.39 s (n=10) → 84.43 s (n=20), i.e. −0.96 s, with val 3.27937 → 3.27917. The maintainer's re-test on newer master gave −1.3 to −1.5 s.
- Motivation: about 28M unique bigrams in the first 400M training tokens.
- Negative results:
  - trigrams "reliably improved val_loss" but cost too much runtime;
  - keeping only the top-100k or top-1M bigrams lost more than it saved;
  - "VIP slots" for the top 16k bigrams gave no gain;
  - fewer rows "did not behave as the sign-trick reasoning predicted".
- Maintainer ClassicLarry was skeptical that per-bigram optima are recovered: with 768 degrees of freedom per row, colliding bigrams "must partly reflect each other".

— [PR #299](https://github.com/KellerJordan/modded-nanogpt/pull/299)

**PR #360 (record #92):**
- The table has 2 channels (bigram and trigram) of 42.3M rows each. The author estimates about 2.53B possible bigrams, so roughly 60 pairs per row, vs about 6,700 at record #89. The pre-existing table was already about 290M params against a 124M transformer.
- Reviewers objected that it is "functionally a lookup table" and asked for a parameter-limited category and for held-out generalization checks. Keller Jordan considered the changes legitimate but had not reproduced them.

— [PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360)

**PR #367 "Retrieval-augmented n-gram hints" (open, Sep 2026):**
- A CPU-trained longest-exact-match model over 6/10/20-gram indexes built from about 37B tokens. It feeds hints through "injection sites".
- Claimed time is 40.5 s → 6.70 s, with val 3.27406. A maintainer said it has "poor generalization and scaling appeal", and CPU rules are pending.
- It is keyed on exact n-grams, with no clustering.

— [PR #367](https://github.com/KellerJordan/modded-nanogpt/pull/367)

**Repository issue/PR search:** a search for cluster, "word embedding", "word-level" or "word class" returned only unrelated items: #393 MoE, #372 adaptive softmax, #367, #300, #264, #230, #224, #155, #145, #143, #117, #65, #57. No speedrun attempt with word-class or cluster-keyed input embeddings was found. — [issue search](https://github.com/KellerJordan/modded-nanogpt/issues?q=cluster%20OR%20%22word%20embedding%22%20OR%20%22word-level%22%20OR%20%22word%20class%22)

### Gaps
- The GitHub web search covers titles and bodies only, not every code diff or comment. A word-class attempt hidden inside a larger PR cannot be ruled out.
- bigram_dim at #62 is assumed to be model_dim (768). The README code says `nn.Embedding(bigram_vocab_size, model_dim)`, and PR #299 confirms (5V, 768).

## Other relevant methods: BLT hash n-grams, SCONE ("Scaling Embedding Layers in Language Models"), memory layers / product-key memory, and modded-nanogpt value embeddings

### Takeaway
All of these key on exact identity (hashed byte n-grams, frequent token n-grams, token IDs) or on contextual hidden states (memory layers). None uses semantic or word-level clusters. "SCONE" and "Scaling Embedding Layers in Language Models" are the same paper.

### Cited Findings
**BLT (Pagnoni et al., Meta, arXiv 2412.09871, Dec 2024):**
- In the local byte encoder, e_i = x_i + Σ_{n=3..8} E_n^hash(RollPolyHash(g_{i,n}) % |E_n^hash|). The result is normalized by the number of n-gram sizes plus one. — [BLT §3.2.1](https://arxiv.org/abs/2412.09871)
- Ablation on a 1B BLT trained on 100B bytes: train-distribution BPB goes from 0.850 with no hashes to 0.826 with n = 3..8 at 400K per n (2M total). Smaller n contributes more than larger n, and per-n-gram vocab size is "the most significant parameter". At 8B, going from 500K to 300K hashes changed BPB by only 0.001, i.e. "diminishing returns" after 300K. — [BLT Table 8, §7](https://arxiv.org/abs/2412.09871)
- They also tried frequency-based n-gram embeddings (Appendix D, not read). — [BLT §3.2.1](https://arxiv.org/abs/2412.09871)

**SCONE / "Scaling Embedding Layers in Language Models" (Yu, Cohen, Ghazi, Huang, Kamath, Kumar, Liu, Zhang, Google; arXiv 2502.01637, v3 23 Oct 2025):**
- SCONE keeps the original vocabulary and adds embeddings for frequent n-grams ("f-grams", up to length 5). For each token, the longest matching f-gram ending at it is used. Its contextualized embedding is produced by a separate "f-gram model" (a transformer) during training, then precomputed and offloaded off-accelerator at inference. — [SCONE abstract, §3](https://arxiv.org/abs/2502.01637)
- A 1B accelerator-resident model outperforms a 1.9B baseline, using about half the inference FLOPs and accelerator memory. Two scaling knobs are studied: number of f-grams (10M to 1B) and f-gram model size (0.6B to 1.8B). — [SCONE abstract, Fig. 1](https://arxiv.org/abs/2502.01637)
- Engram notes that SCONE adds training FLOPs through its auxiliary model, so it is not iso-compute. — [Engram §3.2](https://arxiv.org/abs/2601.07372)

**Memory Layers at Scale (Berges, Oğuz et al., Meta FAIR, arXiv 2412.09764, 20–23 Dec 2024):**
- A trainable key-value memory with product-quantized keys (from Lample et al. 2019) and top-k lookup, queried by the hidden state. It replaces one or more FFN layers. "Memory+" uses 3 memory layers sharing one parameter pool, a swilu gate and qk-norm. — [Berges et al. §3](https://arxiv.org/abs/2412.09764)
- Memory models "generally match the performance of models with twice the number of dense parameters on QA tasks". Memory+ lands between dense models with 2–4× compute. MoE underperforms. With 64M keys (128B memory params), a 1.3B model approaches Llama2-7B. The 8B base with 4096² values (64B memory params) was trained to 1T tokens. Gains are largest on factual QA. — [Berges et al. §5](https://arxiv.org/abs/2412.09764)

**Product-key memory (Lample et al. 2019, arXiv 1907.05242):**
- This is the source of product keys. I did not re-read it this session. From prior knowledge, a 12-layer model with a memory layer outperformed a 24-layer baseline at lower inference cost. Treat this as unverified here. — [Lample et al. 2019](https://arxiv.org/abs/1907.05242)

**modded-nanogpt value embeddings:**
- Record #14, 12/04/24, @KoszarskyB, 4.41 min: "Extra embeddings which are mixed into the values in attention layers (inspired by Zhou et al. 2024)". These are token-ID-indexed tables. Later records added a U-net pattern (#15), sparsification (#17), gates (#55, 12/29/25), untying (#63) and fusing (#65). — [README](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md)
- At #92 there are 201,216 × 768 = 1.55e8 value-embedding params (that is 4 × 50,304 rows). — [ANVIL2 README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-08-30_ANVIL2/README.md)

### Inferences
- These methods are distant from the class code. They share the "sparse lookup adds parameters, not FLOPs" framing, but key on identity (BLT, SCONE, value embeddings) or on dense contextual queries (memory layers).
- Value embeddings show that extra unigram token-ID tables injected at other sites (attention values) help in the speedrun. This hints that the class code might also be worth injecting into values or at multiple layers, not only at the input. That is speculative.

### Gaps
- BLT Appendix D (frequency-based n-gram embeddings) was not read.
- Exactly how SCONE combines the f-gram embedding with the token embedding (replace or add) was not confirmed.

## 2025–2026 follow-ups to Engram and Over-Tokenized (conditional memory, embedding scaling, per-layer embeddings), up to Dec 2026

### Takeaway
2026 produced a large Engram-derived literature: more than 20 arXiv papers, plus production use in DeepSeek-V4.1-Flash and LongCat-Flash-Lite.

Almost all of it keys on exact (hashed) token n-grams. Its innovations are in five areas:
- factorization or sharing of rows (TN-gram, FactorEngram, Chorus);
- read-out sites and gating (N-gram PLE, Chorus, STEM, Gemma PLE);
- learned discrete keys from hidden states (Lngram, Lngram v2, ProtLingo);
- non-learned distributional embeddings (COUNT);
- systems work (quantization, offload, collision-free tiers).

FactorEngram and COUNT are the only ones whose stated motivation is sharing among semantically or distributionally related items. Neither uses explicit word classes.

### Cited Findings
**LongCat-Flash-Lite, "Scaling Embeddings Outperforms Scaling Experts in Language Models" (Liu et al., Meituan; arXiv 2601.21204, 29 Jan 2026):**
- Uses the OE-style n-gram embedding e_i = (1/N)[E_0(t_i) + Σ_{n=2..N} E_n(H_n(t_{i−n+1..i}))] with polynomial rolling hashes and K sub-tables.
- Design rules (stated as "Summary"):
  - introduce n-gram embedding only once expert count exceeds a "sweet spot";
  - allocate ≤50% of total params to it;
  - pick n-gram vocab sizes that "significantly deviate from integer multiples of the base vocabulary size to prevent hash collisions";
  - width amplifies the advantage, while depth diminishes it.
- The resulting model has 68.5B total params (about 3B active), with more than 30B in embeddings.
- It attributes the n-gram embedding to Clark et al. 2022 (CANINE), Huang et al. 2025 and Pagnoni et al. 2025.

— [LongCat 2601.21204](https://arxiv.org/abs/2601.21204)

**STEM (Sadhukhan et al., CMU/Meta; arXiv 2601.10639, ICLR 2026):**
- Replaces the FFN up-projection with a per-layer token-indexed embedding lookup.
- Reports about 3–4% average downstream gains at 350M and 1B, and removes about a third of FFN params.

— [STEM](https://arxiv.org/abs/2601.10639)

**Gemma 3n / Gemma 4 Per-Layer Embeddings (PLE):**
- A second token-ID-indexed table gives each layer a small slice (e.g. 256-dim in gemma-3n-E4B). The hidden state gates the slice before it is projected into the residual stream.
- The tables can be cached off-accelerator.

— [Gemma 3n docs](https://ai.google.dev/gemma/docs/gemma-3n); [Raschka PLE explainer](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/); [STEM](https://arxiv.org/pdf/2601.10639)

**Engram-Nine collision-free hot tier (Tao Lin; arXiv 2601.16531, Jan 2026):**
- Uses a minimal perfect hash for the most frequent n-grams plus a hashed cold tier.
- Iso-parameter, it "does not consistently improve validation loss". The author suggests "collisions act as implicit regularization".

— [2601.16531](https://arxiv.org/abs/2601.16531)

**Tensorized Engram, TN-gram (Zhou et al., Imperial; arXiv 2606.08347, Jun 2026):**
- Uses CP-factorized n-gram embeddings with shared token-position factors, so nested n-grams share latents.
- Matches or beats Engram with far fewer params. It does not cover unigrams.

— [TN-gram](https://arxiv.org/abs/2606.08347); [FactorEngram §5](https://arxiv.org/abs/2609.35578)

**FactorEngram (Yang, Zhou, Miao, Wu, Baidu; arXiv 2609.35578, Sep 2026):**
- Motivation: in Engram "parameters are shared only through hash collisions, which are largely unrelated to semantics… semantically similar n-grams have no mechanism to share any part of their representations."
- Method: retrieve sparse (L1) coefficients, keyed by unigram (direct index), bigram and trigram (hashed), over a learned dictionary of basis vectors shared across patterns. The same dictionary scores the hidden state for basis-level gating.
- 340M backbone, 8K context:

| Model | WikiText PPL | LAMBADA PPL | Avg acc |
|---|---|---|---|
| Transformer | 23.19 | 24.90 | 48.10 |
| Engram | 22.29 | 23.94 | 49.06 |
| Engram + unigram | 22.32 | 24.42 | 48.94 |
| FactorEngram without unigram | 22.74 | 23.76 | 49.20 |
| FactorEngram | 21.29 | 21.69 | 49.82 |

- Removing unigram retrieval "degrades all evaluation metrics". The best insertion point is before attention in middle layers.

— [FactorEngram Table 2, §3, §5](https://arxiv.org/abs/2609.35578)

**Lngram (Zheng et al.; arXiv 2605.24869, May 2026):**
- Learns discrete symbols directly from hidden states: an RMSNorm and projection, with channels split into routes of M bits each (K = 2^M symbols per route). It builds exact n-gram addresses over the symbol streams and looks them up before attention, gated by the hidden state. Counterfactual surrogate gradients are used.
- Claims to outperform Transformer and Engram baselines and to remove dependence on tokenizer IDs.

— [Lngram](https://arxiv.org/abs/2605.24869)

**Lngram v2 (arXiv 2609.03426, Sep 2026):**
- Adds median-based bit balancing. It reports that "learned route codes and n-gram addresses encode semantic information beyond lexical and contextual cues", with a code dictionary of "recurring semantic groups" across 32,585 code coordinates.
- Integrated into Keye30B and KeyeOmni (multimodal MoE).

— [Lngram v2](https://arxiv.org/abs/2609.03426)

**ProtLingo (arXiv 2609.04793, Sep 2026):** maps contextual residue representations to "route-specific discrete codes" and composes local windows into latent n-gram addresses, for protein LMs. — [ProtLingo](https://arxiv.org/abs/2609.04793)

**COUNT (Magnusson, Smith, Koh; arXiv 2610.20456, Oct 2026):**
- Builds an n-gram input embedding with no learned params. For the longest stored suffix history, it takes corpus counts of the top-K next tokens and sums the LM's own unembedding rows weighted by stupid-backoff scores. The result is "summed with the token embedding".
- On 60M–1B OLMo-core ladders, it matches transformers with 46–89% more compute in LM loss, and "as much as an LM with 57% more compute" for 1B. Count tables up to 797 GB sit in host RAM.
- It is Pareto-better than learned n-gram embeddings per learned parameter.

— [COUNT](https://arxiv.org/abs/2610.20456)

**Chorus (Chung, Du; arXiv 2611.23386, Nov 2026):**
- One shared set of n-gram tables, read per layer through hidden-state rescaling and a per-layer projection.
- With 1.2B table params it beats FactorEngram and Engram at 9.6B, and it holds "roughly a 2x effective compute advantage" up to a 1B backbone.

— [Chorus](https://arxiv.org/abs/2611.23386)

**N-gram PLE (Tarjan; arXiv 2612.13575, 8 Dec 2026):**
- Per-layer, channel-gated read-out of an exact-unigram slot plus hashed bigram and trigram slots, at 22 sites.
- Raises the 11-task average by 5.4 points over a dense 1B, vs 0.7 for an equal-size Engram.
- Iso-parameter val loss (299M active, 1.51B total): N-gram PLE 1.7140; LongCat input-layer n-gram embedding 1.7712–1.7740; dense 1.8196.

— [N-gram PLE Table 12](https://arxiv.org/abs/2612.13575)

**Production use and other systems/robustness work:**
- Low-Bit N-Gram Embeddings (Chung, Du; arXiv 2610.31646): "DeepSeek-V4.1-Flash… allocates 196 billion parameters to its Engram n-gram memory". 4-bit tables keep more than 99% of the loss gain. I only have this production claim second-hand. — [2610.31646](https://arxiv.org/abs/2610.31646)
- Tokenizer-Agnostic Engram (arXiv 2607.29065): polynomial byte-level hashing so byte-equivalent token sequences collide on purpose. — [2607.29065](https://arxiv.org/abs/2607.29065)
- Memory Grafting (arXiv 2605.20948): frozen hidden states of a pretrained model serve as values for frequent n-grams, with exact longest-match lookup and Engram fallback. At 2.8B, average score is 51.95 for MoE, 52.43 for Engram and 53.86 for Memory Grafting. — [2605.20948](https://arxiv.org/abs/2605.20948)

**Other 2026 Engram-related work:** EngramEdit (2610.10533), Delta N-gram (2610.31125), BadEngram (2609.13478), Let the Gate Decide (2610.35985), N-Gram Memories at Two Bits (2610.21810), and Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (2611.13413). All of these use hashed exact-n-gram keys; I read the titles and abstracts only. — arXiv API listing (e.g. [2610.10533](https://arxiv.org/abs/2610.10533), [2610.31125](https://arxiv.org/abs/2610.31125))

### Inferences
- The field has moved toward per-layer, gated read-out (N-gram PLE, Chorus, FactorEngram, Gemma PLE, STEM) and away from input-only addition. N-gram PLE shows input-layer n-gram embedding is about 0.057 nats worse than per-layer read-out at equal params.
- For the class code this suggests one ablation: inject C_class at every layer with per-layer scalars, as the speedrun bigram already does, not only at e_t.
- Engram-Nine's "collisions act as regularization" and FactorEngram's "share across semantically similar patterns" are both indirect support for the hypothesis that structured sharing among keys helps. They are the best framing hooks for the class code.
- COUNT is a strong conceptual neighbour. For a unigram history, its embedding of token w is a corpus-frequency-weighted sum of unembeddings of w's typical successors, i.e. a distributional signature. Tokens with similar right-context distributions get similar extra embeddings, which amounts to soft distributional clustering at zero learned params. The class code is the hard-clustered, learned-row, word-level analogue. Comparing against COUNT restricted to unigram/word histories would be a strong ablation.

### Gaps
- Full texts of TN-gram, Chorus, Lngram v2 and the Engram systems papers were read only at abstract or grep level, so exact numbers beyond those quoted are missing.
- Whether any of these papers tested word-level keys or external clusters was checked by grep of five PDFs (Lngram, Lngram v2, FactorEngram, COUNT, N-gram PLE, Chorus, TN-gram) for "cluster", "k-means", "codebook", "Brown" and "word class". The only hits were the semantic analysis in Lngram v2 and FactorEngram's motivation.

## Does any of these use word-level or semantic clusters instead of, or in addition to, exact or hashed n-gram identity? Is there any "cluster vs hash" comparison? Including older lineages.

### Takeaway
No reviewed work adds a learned embedding for an external, distributional, whole-word class to the token embedding of a decoder LM, and none does causal-prefix-word class lookup.

The nearest precedents each share one or two ingredients:
- N-grammer: learned similarity clusters of token embeddings, used as bigram keys.
- Sennrich & Haddow 2016: word-level class features (POS, lemma, morphology) copied to every BPE subword of the word and concatenated as extra input embeddings, in an NMT encoder.
- Engram: surface-form class collapse before hashing.
- FactorEngram: semantic sharing via a shared basis, including unigrams.
- COUNT: a distributional, count-derived input embedding.
- Compositional-code embeddings (Shu & Nakayama 2017; QR trick 2019): an embedding is a sum of codebook vectors selected by discrete codes, i.e. a word's embedding is built from several "class" embeddings, but as a replacement for the table, for compression.

The only explicit cluster-vs-hash comparison remains N-grammer Table 1, and it is mixed. The only collision-structure study is Engram-Nine, where collision-free is no better.

### Cited Findings
- **N-grammer** (cluster IDs vs raw-ID hash): see its section above. — [N-grammer](https://arxiv.org/abs/2207.06366)
- **Sennrich & Haddow (WMT 2016):**
  - They "generalize the embedding layer of the encoder… to support the inclusion of arbitrary features": morphology, POS, dependency labels, lemma and subword IOB tags. Separate embeddings are looked up per feature and concatenated.
  - "All other features are originally word-level features. To annotate the segmented source text with features, we copy the word's feature value to all its subword units."
  - Gains are reported in perplexity, BLEU and CHRF3.

  — [arXiv 1606.02892](https://arxiv.org/abs/1606.02892)
- **Engram tokenizer compression** (NFKC + lowercasing surjection, 23% reduction; ablation harmful when removed). — [Engram](https://arxiv.org/abs/2601.07372)
- **FactorEngram** (shared basis dictionary motivated by semantic sharing; unigram retrieval helps). — [FactorEngram](https://arxiv.org/abs/2609.35578)
- **COUNT** (distributional, count-weighted unembedding sum added to the token embedding). — [COUNT](https://arxiv.org/abs/2610.20456)
- **Lngram v2** (learned codes from hidden states turn out to encode semantic groups). — [Lngram v2](https://arxiv.org/abs/2609.03426)
- **Shu & Nakayama 2017:** constructs "the embeddings with few basis vectors. For each word, the composition of basis vectors is determined by a hash code", using multi-codebook quantization learned with Gumbel-softmax. Compression is 94–99% in NMT "without performance loss". — [arXiv 1711.01068](https://arxiv.org/abs/1711.01068)
- **Shi et al. 2019 (QR / complementary-partition compositional embeddings):** a unique embedding per category is built by combining embeddings from several smaller tables indexed by complementary partitions, e.g. quotient and remainder. This is "a specific fixed codebook", used in recommenders. — [arXiv 1909.02107](https://arxiv.org/abs/1909.02107)
- **Svenstrup et al. 2017 hash embeddings:** each token is a learned k-weighted combination of k vectors chosen by hashing from a shared pool. This is cited by speedrun record #62 as the inspiration. — [arXiv 1709.03933](https://arxiv.org/abs/1709.03933)
- **Edman & Fraser 2025 (BabyLM):** "sub-token embeddings", adding to the token embedding a projection of an n-hot vector over vocabulary entries contained in the token. The details come from the search-result summary only, and the paper says this improves morphological generalization. — [arXiv 2510.20475](https://arxiv.org/abs/2510.20475)
- **Neubig & Dyer 2016:** a hybrid of count-based and neural LMs via mixture weights. COUNT names it as most similar to COUNT. — [arXiv 1606.00499](https://arxiv.org/abs/1606.00499)
- **Engram related work:** points to recommender-system "learned semantic identifiers" (Rajput et al. 2023; Singh et al. 2024) replacing arbitrary item IDs. These are not applied to LM input tokens. — [Engram §7](https://arxiv.org/abs/2601.07372)
- **Web and arXiv searches** for word clusters, Brown clusters or class embeddings added to transformer input embeddings found nothing directly matching. Examples of unrelated results: [arXiv 1911.11506](https://arxiv.org/pdf/1911.11506v1) (word-class embeddings for supervised classification) and [arXiv 2210.13536](https://arxiv.org/pdf/2210.13536) (k-means token clustering as a pretraining objective).

### Closeness-rated catalogue
Scale: 5 = the same idea; 1 = shares only the "sparse lookup, no FLOPs" framing.

| # | Work (date) | Key | Injection | Closeness | Why |
|---|---|---|---|---|---|
| 1 | N-grammer, Roy et al. (Jul 2022) [link](https://arxiv.org/abs/2207.06366) | bigram of online PQ k-means clusters of token embeddings (8 heads × 4–8K) | LN+concat at input | **4** | learned similarity classes at input; but token-level, bigram-only, self-clustered, large |
| 2 | Linguistic Input Features, Sennrich & Haddow (Jun 2016) [link](https://arxiv.org/abs/1606.02892) | word-level POS/lemma/morph classes copied to all subwords | concat to encoder input | **3.5** | word-level class embedding shared by a word's subwords; but supervised linguistic classes, encoder (non-causal: the full word's class is visible on its first subword) |
| 3 | FactorEngram (Sep 2026) [link](https://arxiv.org/abs/2609.35578) | unigram + hashed 2/3-grams → sparse coefficients over shared basis | gated branch, mid layers | **3** | explicitly aims to share among semantically similar patterns, incl. unigrams; but learned soft sharing, not clusters |
| 4 | COUNT (Oct 2026) [link](https://arxiv.org/abs/2610.20456) | longest-suffix n-gram → corpus next-token counts → weighted unembeddings | summed with token embedding at input | **3** | distributional, zero-learned-param input code; soft distributional similarity; but n-gram-specific and continuous |
| 5 | Engram tokenizer compression (Jan 2026) [link](https://arxiv.org/abs/2601.07372) | NFKC/lowercase surjection V→V′ before hashing | (inside Engram) | **3** | deterministic class map that merges related token IDs, and helps; but surface-form, not distributional, and not embedded by itself |
| 6 | Compositional code learning, Shu & Nakayama (Nov 2017) [link](https://arxiv.org/abs/1711.01068) | learned multi-codebook discrete codes per word | sum of code vectors replaces the embedding | 2.5 | word = sum of "class" vectors; but compression, replaces the table |
| 7 | Lngram (May 2026) [link](https://arxiv.org/abs/2605.24869) | n-grams over binary codes from hidden states | gated residual, early layers | 2.5 | learned discrete classes as keys; contextual, not word-type |
| 8 | Lngram v2 (Sep 2026) [link](https://arxiv.org/abs/2609.03426) | balanced binary route codes | same | 2.5 | codes shown to form semantic groups |
| 9 | QR compositional embeddings, Shi et al. (Sep 2019) [link](https://arxiv.org/abs/1909.02107) | quotient/remainder partitions | combined embeddings replace the table | 2 | class + residual decomposition; arbitrary partitions |
| 10 | Over-Encoding, Huang et al. (Jan 2025, ICML) [link](https://arxiv.org/abs/2501.16975) | modulo-hashed exact 2/3-grams | summed at input | 2 | same site and cost framing; identity keys |
| 11 | Engram, Cheng et al. (Jan 2026) [link](https://arxiv.org/abs/2601.07372) | hashed normalized 2/3-grams | gated, layers 2 and 15 | 2 | — |
| 12 | modded-nanogpt bigram hash #62 (Jan 2026) [link](https://github.com/KellerJordan/modded-nanogpt/pull/201) | XOR-hash (prev, curr) | every layer, scalar lambdas | 2 | the planned baseline; identity keys |
| 13 | TN-gram (Jun 2026) [link](https://arxiv.org/abs/2606.08347) | CP-factorized n-grams | Engram-style | 2 | shared latents across n-grams |
| 14 | LongCat-Flash-Lite (Jan 2026) [link](https://arxiv.org/abs/2601.21204) | hashed n-grams | averaged with E_0 at input | 2 | production input-side n-gram embedding |
| 15 | N-gram PLE (Dec 2026) [link](https://arxiv.org/abs/2612.13575) | exact unigram + hashed 2/3-grams | per-layer channel gates | 2 | shows per-layer read-out beats input-layer read-out |
| 16 | Sub-token n-hot embeddings, Edman & Fraser (Oct 2025) [link](https://arxiv.org/abs/2510.20475) | vocab entries contained in the token | added to token embedding | 2 | additive structural feature at input |
| 17 | ProtLingo (Sep 2026) [link](https://arxiv.org/abs/2609.04793) | latent codes → n-gram addresses (protein) | residual | 1.5 | — |
| 18 | Engram-Nine (Jan 2026) [link](https://arxiv.org/abs/2601.16531) | perfect-hash hot tier | Engram | 1.5 | collisions act as regularization |
| 19 | Sign trick, PR #299 (May–Jun 2026) [link](https://github.com/KellerJordan/modded-nanogpt/pull/299) | ±1 masks on shared rows | — | 1.5 | anti-sharing device; the opposite of the class code's intent |
| 20 | Record #92 n-gram table, PR #360 (Aug 2026) [link](https://github.com/KellerJordan/modded-nanogpt/pull/360) | 2×42.3M-row bigram/trigram hash | input gate | 1.5 | — |
| 21 | Chorus (Nov 2026) [link](https://arxiv.org/abs/2611.23386) | shared n-gram tables | per-layer adapted | 1.5 | — |
| 22 | Gemma 3n PLE (2025) [link](https://ai.google.dev/gemma/docs/gemma-3n) | token ID | per-layer gated | 1.5 | unigram identity only |
| 23 | STEM (Jan 2026, ICLR) [link](https://arxiv.org/abs/2601.10639) | token ID | replaces FFN up-proj | 1.5 | — |
| 24 | modded-nanogpt value embeddings (#14, Dec 2024) [link](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md) | token ID | attention values | 1.5 | — |
| 25 | BLT hash n-grams (Dec 2024) [link](https://arxiv.org/abs/2412.09871) | rolling-hash byte 3–8-grams | added in byte encoder | 1.5 | — |
| 26 | SCONE (Feb 2025) [link](https://arxiv.org/abs/2502.01637) | frequent n-grams, f-gram model | input | 1.5 | — |
| 27 | Memory Grafting (May 2026) [link](https://arxiv.org/abs/2605.20948) | exact frequent n-grams → frozen LM states | gated | 1.5 | — |
| 28 | Tokenizer-agnostic Engram (Jul 2026) [link](https://arxiv.org/abs/2607.29065) | byte-polynomial hash | Engram | 1.5 | intentional collisions of byte-equivalent sequences |
| 29 | Hash embeddings, Svenstrup et al. (Sep 2017) [link](https://arxiv.org/abs/1709.03933) | hashed shared pool | replaces embedding | 1.5 | — |
| 30 | Memory Layers at Scale (Dec 2024) [link](https://arxiv.org/abs/2412.09764) | product keys on hidden state | replaces FFN | 1 | — |
| 31 | Product-key memory, Lample et al. (Jul 2019) [link](https://arxiv.org/abs/1907.05242) | product keys | mid-layer | 1 | 12-layer + memory beats 24-layer baseline, 2× faster at inference |
| 32 | Retrieval n-gram hints, PR #367 (Sep 2026) [link](https://github.com/KellerJordan/modded-nanogpt/pull/367) | longest exact 6/10/20-gram match | injection sites | 1 | — |
| 33 | Low-bit n-gram embeddings (Oct 2026) [link](https://arxiv.org/abs/2610.31646) | — | — | 1 | production scale (DeepSeek-V4.1-Flash 196B Engram) |

### The closest 5 matches
1. **N-grammer** (2022). It is the only LM paper that clusters token embeddings by similarity and uses the cluster IDs to build input-side embeddings, and the only one with a cluster-vs-raw-hash ablation (mixed result, single runs).
   - What separates the class code: word-level rather than token-level clusters; causal-prefix lookup; fixed external distributional clusters rather than online self-clustering; a unigram class code added to E_token rather than a class-bigram concatenated; K ≤ 512 with about 0.4M params rather than 8 × 8K clusters with 12–109M params.
2. **Sennrich & Haddow 2016.** Word-level categorical features are embedded and attached to every subword of the word.
   - What separates the class code: unsupervised distributional classes rather than parser or tagger output; decoder-side causal use, where the class must be inferred from the prefix spelled so far, which is the class code's key technical novelty; additive rather than concatenated; pretraining LM evaluation and scaling.
3. **FactorEngram** (Sep 2026). It explicitly argues hashed memories lack sharing among semantically similar patterns, and fixes this with a learned shared basis, unigrams included.
   - What separates the class code: explicit, interpretable, external hard classes; essentially no params or FLOPs (FactorEngram adds gating and reconstruction compute); word-level prefix awareness.
4. **COUNT** (Oct 2026). It adds a distributional, corpus-statistics-derived embedding to the token embedding at the input, with no learned params, and reports compute-equivalent gains.
   - What separates the class code: hard word-type clusters with learned rows rather than continuous count-weighted unembedding mixtures per n-gram history; no host-RAM tables; word-level.
5. **Engram tokenizer compression** (Jan 2026). It collapses related token IDs to canonical classes before lookup and shows this matters.
   - What separates the class code: distributional or semantic rather than orthographic classes; used as a standalone additive unigram code rather than as a hash key.

Runner-up: compositional-code embeddings (Shu & Nakayama 2017). There, each word's embedding is a sum of learned codebook vectors, which is formally "sum of class embeddings", but as a compression replacement for E rather than an augmentation.

### Inferences
- The novelty claim is defensible if it is stated narrowly: an additive, word-level, distributional class code, with causal-prefix-word lookup for multi-token words, in decoder LM pretraining, at about K·d params. It is not defensible as "semantic clusters for input embeddings" in general: N-grammer, FactorEngram and Sennrich & Haddow each cover part of that.
- Reviewers will ask for these ablations:
  - random classes at the same K (Engram-Nine suggests random sharing can itself regularize);
  - token-level vs word-level classes;
  - N-grammer-style class-bigram;
  - COUNT-like distributional soft code;
  - the class code on top of the speedrun bigram hash (it already gives prev-token identity);
  - per-layer injection vs input-only (N-gram PLE and FactorEngram found per-layer or mid-layer reading better).
- For an equal-parameter comparison with the speedrun bigram hash, note that the stock tables are 72M–145M params (#83/#89) to 65B (#92), against at most 0.4M for the class code. PR #299 found that cutting rows "did not behave as predicted". A K-row bigram hash is a degenerate baseline, so add a comparison at the stock bigram size with the class code stacked on top.

### Gaps
- Semantic Scholar and OpenReview were not reachable (hosts blocked), so forward-citation chains are reconstructed from arXiv keyword search and related-work sections, not from exhaustive citation lists. A low-visibility paper citing N-grammer that uses word classes could have been missed.
- RNN-era class-based input features were not exhaustively surveyed: Brown clusters as features (Turian et al. 2010) and factored LMs (Bilmes & Kirchhoff 2003; Alexandrescu & Kirchhoff 2006). These are known from memory only and are not verified here. They are likely relevant prior art for "class features at input" in pre-transformer LMs.
- Syntax-infused transformers that add POS embeddings to token embeddings exist from memory (e.g. Sundararaman et al. 2019), but I did not verify them in this session.
