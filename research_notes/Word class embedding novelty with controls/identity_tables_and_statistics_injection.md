# Competing explanations for the class-embedding gain: (a) exact identity / lookup tables and (b) injecting corpus co-occurrence statistics

Reference experiment (for the closeness ratings): a 2-layer transformer LM trained on TinyStories, 512-piece BPE, 16M training words. For each token, the model adds C[class(w)] to the input embedding, where w is the prefix word spelled so far. Classes are K=64 clusters computed from the training split's bigram co-occurrence counts. The gain is 0.054 nats/word at d=128. Random classes give nothing. Real classes match a plain model with 1.24x the parameters. A 4,096-row exact prefix-word table is being run now. Closeness is rated 1-5 per item: 5 means nearly the same manipulation, setting and scale; 1 means only a distant conceptual relative. Conversions used: 1 bit = 0.693 nats. "Verified" means I read the number in the primary paper's text or tables. "Unverified" means it came from an abstract, a search snippet or a third-party summary.

## Q1. Exact identity, unigram or word-level lookup tables in subword LMs (Engram, FactorEngram, COUNT, MoWE, Over-Encoding, N-Grammer, TN-gram, L3, STEM), and how they compare with shared or clustered structure

### Takeaway
The 2025-2026 "conditional memory" literature consistently finds that exact n-gram or identity tables help at billion-token scale. Adding a plain exact **unigram** table on top of the token embedding adds roughly nothing (Over-Encoding 1-gram-only = baseline; Engram+unigram ≈ Engram). Several papers find that adding **shared/factorized or canonicalized** structure on top of exact tables helps further: FactorEngram's shared dictionary, TN-gram's shared CP factors, Engram's tokenizer-compression merge of surface variants, and N-Grammer's cluster-ID bigrams at 4K clusters. The evidence for sharing is mixed and small in magnitude, and none of it comes from a data-limited regime like ours.

### Cited Findings
**Engram (DeepSeek, Cheng et al., arXiv 2601.07372, Jan 2026)** [closeness 3/5]
- Engram uses hashed 2-gram and 3-gram embedding tables (K hash heads per order, prime-sized tables, multiplicative-XOR hash), gated by the hidden state and inserted at early layers (Layers 2 and 15 in Engram-27B: max n=3, 8 heads, dim 1280). — [Engram, arXiv 2601.07372v2 HTML](https://arxiv.org/html/2601.07372v2)
- Equation 2 concatenates n = 2..N, so there is **no unigram (1-gram) table**, and the text gives no rationale and no unigram ablation. A third party also notes that Engram "directly stores N-gram embeddings … without memorizing unigrams." — [Engram](https://arxiv.org/html/2601.07372v2); [FactorEngram related work](https://arxiv.org/pdf/2609.35578)
- **Tokenizer compression**: a surjective map collapses token IDs into canonical IDs (NFKC, lowercasing and similar steps) before n-gram hashing. It reduces the effective vocabulary of the 128k tokenizer by about 23% (23.43% in Table 6). In the 3B-MoE ablation, the paper lists tokenizer compression with multi-branch fusion and context-aware gating as the three components that "yield the most significant gains." The per-component loss deltas appear only in Figure 5, not in the text (unverified magnitude). — [Engram](https://arxiv.org/html/2601.07372v2)
- Ablation reference: on a 3B MoE backbone with a 1.6B Engram budget (2+3-grams at layers 2 and 6), validation loss is 1.768 vs 1.808 for the MoE baseline (Δ=0.040 nats/token). Allocating capacity to 4-grams is "slightly suboptimal" at this budget (no number given). Removing the short convolution "only marginally degrades." — [Engram](https://arxiv.org/html/2601.07372v2)
- **U-shaped sparsity allocation**: with ρ the share of sparse parameters given to MoE experts, the optimum is ρ≈75-80% (about 20-25% to Engram). In the 10B regime (6×10²⁰ FLOPs), validation loss falls from 1.7248 (pure MoE) to 1.7109 at ρ≈80% (Δ=0.0139). Engram at ρ≈40% about matches pure MoE. — [Engram](https://arxiv.org/html/2601.07372v2)
- **Infinite-memory regime**: loss vs number of slots (2.58×10⁵ to 1.0×10⁷) "follows a strict power law (linear in log-space)." The paper claims Engram gets more out of the same memory than OverEncoding. — [Engram](https://arxiv.org/html/2601.07372v2)
- Main scale (262B tokens, 3.8B activated params): MoE-27B Pile loss 2.091 / val 1.768, Engram-27B 1.960 / 1.634 (Δval = 0.134), Engram-40B 1.942 / 1.610. MMLU goes 57.4→60.4 in the table, while the abstract says +3.4 (internal discrepancy). BBH +5.0, ARC-C +3.7. — [Engram](https://arxiv.org/html/2601.07372v2)
- Mechanism claims: Engram lowers early-layer KL in LogitLens, and Engram-27B layer 5 aligns (CKA) with about layer 12 of the MoE ("effectively deepening"). Gates fire on completed multi-token named entities and formulaic phrases. Suppressing Engram at inference keeps only 29-44% of factual-QA performance (TriviaQA 29%) but 81-93% of reading comprehension. — [Engram](https://arxiv.org/html/2601.07372v2)

**FactorEngram (Yang, Zhou, Miao, Wu; arXiv 2609.35578, Sep 2026)** [closeness 3/5]
- Motivation (verbatim idea): in hashed n-gram memories, "parameters are shared only through hash collisions, which are largely unrelated to semantics," so semantically similar n-grams "have no mechanism to share any part of their representations." FactorEngram stores sparsity-regularized (L1) coefficients per pattern over a **dictionary of basis vectors shared across patterns**, with basis-level gating. It retrieves unigram (direct indexing, 32K-entry table), bigram and trigram patterns. — [FactorEngram PDF](https://arxiv.org/pdf/2609.35578)
- Setup: 340M backbone on 30B FineWeb-Edu tokens, and 1B backbone on 120B tokens. 32K vocab, 8K context, 1B/2B lookup parameters, memory inserted before attention at layers 10 and 12. — [FactorEngram](https://arxiv.org/pdf/2609.35578)
- Main results (WikiText PPL / LAMBADA PPL / avg acc): at 340M, Transformer 23.19/24.90/48.10, Engram 22.29/23.94/49.06, FactorEngram 21.29/21.69/49.82. At 1B, Transformer 15.57/11.73/55.61, Engram 15.60/11.83/55.81, FactorEngram 15.57/11.39/55.80. **At 1B, neither Engram nor FactorEngram improves WikiText PPL over the plain Transformer.** — [FactorEngram Table 1](https://arxiv.org/pdf/2609.35578)
- **Unigram ablation (Table 2, 340M)**:
  - **Engram + unigram**: 22.32 / 24.42 / 48.94, vs Engram 22.29 / 23.94 / 49.06. Adding an exact unigram table to a plain (dense-row) memory does *not* help LM perplexity and slightly hurts. It helps needle retrieval (NIAH-3 15.0→29.2).
  - **FactorEngram − unigram**: 22.74 / 23.76 / 49.20, vs full FactorEngram 21.29 / 21.69 / 49.82. With the shared dictionary, the unigram branch is worth about 1.45 WikiText PPL.
  - Scalar-gate variant: 22.85 / 25.66 / 48.15.
  - Source: [FactorEngram Table 2](https://arxiv.org/pdf/2609.35578)
- Factorization vs dense rows: compared with Engram (+unigram), FactorEngram cuts WikiText PPL 22.32→21.29 and LAMBADA 24.42→21.69 (+0.92 acc). Sparsity λ=0 still gives 21.47 (so most of the gain does not need sparsity), and λ=10⁻² degrades to 23.89. — [FactorEngram Tables 2-3](https://arxiv.org/pdf/2609.35578)
- Limitation stated by the authors: evaluated only at 340M and 1B. — [FactorEngram](https://arxiv.org/pdf/2609.35578)

**TN-gram / "Tensorizing Engram" (Zhou et al., arXiv 2606.08347, ICML 2026)** [closeness 2/5]
- Replaces per-order hash tables with shared CP factors across n-gram orders. The argument is that nested n-grams should share latents and that unseen n-grams can get embeddings from shared low-rank structure. Rare/unseen-n-gram benefit and low-data benefit are **not** measured, only argued. — [TN-gram HTML](https://arxiv.org/html/2606.08347v1)
- 9-layer GPT, d=512, about 3.1B tokens (6,000 steps × 524K tokens; my arithmetic), 5-grams: val BPB raw 1.251 / Engram 1.209 / TN-gram 1.208, CORE 0.060 / 0.072 / 0.083. Added params are 26M (Engram) vs 19M (TN-gram). 18-layer: 1.086 / 1.070 / 1.071. At N=2, TN-gram is "slightly higher" val loss than Engram. No unigram branch ("unigrams are already covered by standard token embeddings"). — [TN-gram](https://arxiv.org/html/2606.08347v1)

**COUNT (Magnusson, Smith, Koh; arXiv 2610.20456, Oct 2026)**: see Q3. This is the closest neural analogue to "injecting compressed co-occurrence statistics as an added input embedding."

**MoWE: Memory Augmented LMs through Mixture of Word Experts (dos Santos et al., arXiv 2311.10768, NAACL 2024)** [closeness 3/5]
- Each token is routed to an expert chosen by a **fixed hash of its whole-word id** in a large auxiliary routing vocabulary (about 1M words from Wikidata/C4 by frequency), not by learned routing. T5.1.1 backbone with 4 MoWE layers × 32K experts, parameters shared across MoWE layers, about 1T pretraining tokens. — [MoWE PDF](https://arxiv.org/pdf/2311.10768)
- The authors say that "using complete words instead of word pieces to perform routing is a strong inductive bias that makes it easier for the experts to specialize on specific words." They also say it is "more efficient (both in terms of memory and training signal) to have fewer experts than vocabulary entries and share some experts across multiple routing ids." Here the sharing is by hash, not semantic. — [MoWE](https://arxiv.org/pdf/2311.10768)
- Results: MoWE-Base (31B sparse params) vs T5.1.1-Base: TriviaQA 39.4 vs 24.2, WebQ 35.7 vs 28.2, NQ 29.6 vs 25.7, SuperGLUE 83.5 vs 77.2. Against GShard MoE-Top2 at a matched 2B: TQA 29.8 vs 26.5. — [MoWE Tables 1-2](https://arxiv.org/pdf/2311.10768)
- **Routing-vocabulary size ablation** (T5.1.1-Base backbone, 15.5B sparse params): TriviaQA F1 rises from 34.3 (32K) to about 35.2-35.6 (262K-1M), "~2 points … above 262K." The authors say improvements are "more pronounced when training for longer." In the longer-trained Figure 5, my reading of the figure labels is TQA about 37.2 → 39.1 → 39.0 and NQ about 32.8 → 33.9 → 34.3 for 32K/262K/1M (figure-read, moderate uncertainty). The gains are on knowledge-intensive tasks, not LM loss. — [MoWE Figs 4-5](https://arxiv.org/pdf/2311.10768)

**Over-Tokenized Transformer / Over-Encoding (Huang et al., arXiv 2501.16975, ICML 2025)** [closeness 3/5]
- Adds hashed 1-, 2- and 3-gram input embeddings (up to 12.8M rows, sliced low-rank). Loss falls log-linearly in table size: loss = 2.6754 − 0.0256·log10(m), about 0.015 per 4× rows. OLMo2-400M + OE-12.8M matches a 1B baseline. OLMo2-1B: −0.12 loss at 400B tokens and −0.14 at 1T. OLMoE-1.3B: 2.554→2.472. — [Over-Encoding HTML](https://arxiv.org/html/2501.16975v2)
- **Exact-unigram ablation (Table 3, 50B tokens)**: the "1-gram only" row gives 2.714, *identical to the baseline*. A second exact token-identity table adds nothing. 1+2-gram (k=4) gives 2.670 and 1+2+3 gives 2.667. A "2-gram only" row gives 2.785, worse than baseline; I could not confirm whether that row also drops the base embedding. Hash conflicts matter: m=64V gives 2.702 vs coprime m=3.2M at 2.678. — [Over-Encoding](https://arxiv.org/html/2501.16975v2)
- Synthetic CFG experiment (12-layer models of 2.4M and 85M params): the 3-gram *input* encoder improved all sizes. The 3-gram *output* decoder hurt small models. The authors' explanation is that a larger input vocabulary always helps, while finer output supervision burdens underfitting small models. — [Over-Encoding](https://arxiv.org/html/2501.16975v2)

**N-Grammer (Roy et al., arXiv 2207.06366, 2022)** [closeness 4/5; the closest published "cluster-ID embedding added to input" design]
- Token embeddings are clustered online with mini-batch k-means into k ∈ {4096, 8192} discrete latent IDs per head. Bigram IDs of cluster pairs (z_i + k·z_{i−1}) are hashed into a 196K or 393K bigram table. The LayerNormed bigram embedding is concatenated with the unigram embedding at the input. There is also a "simple version" that hashes raw token-ID bigrams with no clusters. — [N-Grammer PDF](https://arxiv.org/pdf/2207.06366)
- C4 test PPL, 16-layer d=1024, 1M steps × batch 256 × seq 1024 (about 268B tokens; my arithmetic): Transformer 15.32 (234M), Transformer-L 14.70 (284M), Primer 15.10.
  - Token-ID bigrams (196K): 15.36 / 15.27 / 15.50 at 12.5 / 25 / 50% bigram dim.
  - **4K-cluster bigrams (196K): 15.26 / 15.07 / 15.01.**
  - 8K-cluster bigrams (196K): 15.58 / 15.44 / 15.01.
  - Best: 8K clusters with 393K vocab at 50% dim, 14.79 (343M params), "matching Transformer-L."
  - Source: [N-Grammer Table 1](https://arxiv.org/pdf/2207.06366)
- Position ablation: input-level placement is best (14.79), vs after the first layer 14.92, mid 15.13 and end 15.17. — [N-Grammer Table 2](https://arxiv.org/pdf/2207.06366)
- Learned clusters show thematic groupings (e.g., arts/entertainment). — [N-Grammer](https://arxiv.org/pdf/2207.06366)

**L3: Large Lookup Layers (Tseng & De Sa, arXiv 2601.21461, ICML 2026)** [closeness 2/5]
- Static token-ID routing to a per-token *set* of embeddings, aggregated by attention from the hidden state. The 710K embeddings are allocated by an LZW-style frequency procedure, capped at k=512 per token, so common tokens get many rows and rare tokens get 1. **Uniform allocation (4 per token) "performs poorly"** (numbers only in a figure). — [L3 HTML](https://arxiv.org/html/2601.21461v2)
- FineWeb-Edu, 10-30B tokens. PPL dense → 2×L3: 22.02→20.23 (800M), 18.83→16.72 (1.5B), 15.43→14.51 (2.6B). No plain context-free per-token-table baseline is reported. — [L3](https://arxiv.org/html/2601.21461v2)

**STEM (Sadhukhan et al., arXiv 2601.10639, ICLR 2026)** [closeness 2/5]
- Replaces the FFN up-projection with a token-ID-indexed, layer-local embedding table. The authors report about 3-4% accuracy gains at 350M and 1B, concentrated on knowledge/reasoning tasks. Numbers are from search summaries (unverified). — [STEM arXiv](https://arxiv.org/abs/2601.10639)

**WordBERT: Pretraining without Wordpieces (Feng et al., arXiv 2202.12142, 2022)** [closeness 2/5]
- A BERT over a 500K-1M (and 1.9M GloVe-initialized) whole-word vocabulary beats wordpiece BERT on cloze, MRC, POS, chunking and NER. The authors attribute the "major advantage" to "low-frequency words and rare words." These are abstract-level claims; I did not extract numbers. — [WordBERT abstract](https://arxiv.org/abs/2202.12142)

### Inferences
- **A whole-word prefix table is not redundant with BPE token embeddings.** Over-Encoding shows that a duplicate token-level unigram table adds nothing (2.714 = baseline). Our 4,096-row prefix-word table keys on the *word spelled so far*, which spans several of the 512 BPE pieces. It is therefore closer to a variable-order n-gram (Engram/Over-Encoding 2-3-grams) or a MoWE-style whole-word key than to a unigram table. The literature predicts it will help, and that some of the class gain may be "the model gets to know the whole word early" rather than "class sharing."
- In our design the class code and the exact table differ only in **parameter tying**. FactorEngram and TN-gram are the main published tests of "exact rows vs shared factors." Both report that sharing helps on top of exact tables at 340M-1B / 3-30B tokens. However, FactorEngram's gain vanishes on WikiText PPL at 1B/120B, and TN-gram's LM-loss gain over Engram is within 0.001 BPB. Engram's tokenizer compression is a hand-designed many-to-one sharing (a crude "class" of surface variants) and is among its most important components. N-Grammer is the only paper that compares cluster-keyed vs identity-keyed bigram tables head-to-head; it finds clusters better at 4K clusters (−0.1 to −0.5 PPL) but not consistently at 8K. Overall: sharing helps modestly and inconsistently at scale, which is consistent with a sharing benefit that shrinks with data. That last step is an inference; no paper sweeps data size.
- None of these papers uses *corpus-count-derived* clusters. N-Grammer clusters learned embeddings, FactorEngram learns its dictionary, and Engram's merge is orthographic. Our classes, built from training-split bigram counts, are therefore closer to COUNT and Goodman-style conditional clusters (Q3, Q5) than to these lookup papers.

### Gaps
- Engram's tokenizer-compression and component ablation magnitudes appear only in Figure 5. I could not extract them from the text.
- No paper found sweeps training data size for an exact vs shared lookup table. All modern lookup-table papers train on ≥3B tokens, more than 100× our 16M words.
- MoWE has no LM-loss ablation of whole-word vs wordpiece routing in the text I read. The statement is a qualitative claim, and the vocabulary-size ablation is on QA F1.
- STEM, WordBERT and TN-gram low-data claims are abstract-level or motivational only.

## Q2. Pretrained static embedding initialization (word2vec/GloVe/fastText/SVD/PPMI) for transformers/LMs: does it help pretraining loss, and does the gain persist at scale?

### Takeaway
There is little modern evidence that static distributional initialization improves *LM pretraining loss* for transformers trained from scratch. The best controlled study finds that GloVe/T5 init is often **worse** than random unless rescaled, because of scale mismatch rather than semantics. The BabyLM grammar-induction-embedding init showed no benefit over a random-embedding control. I found no study of SVD/PPMI initialization for transformer LM pretraining and no study showing the gain persists at scale.

### Cited Findings
- **Kim, Balasubramanian & Kang, "On Initializing Transformers with Pre-trained Embeddings" (arXiv 2407.12514, 2024)** [closeness 2/5]: when training transformers from scratch, GloVe and T5/mT5 sub-word embeddings "performed much worse than random initialization," while BERT/mBERT embeddings did better. Standardizing GloVe/T5/mT5 to a narrow Xavier-like range gave "substantial gains." The proposed causes are a wide value distribution (saturation) and large values swamping positional encodings. The abstract reports no semantic-vs-distribution control (e.g., shuffled vectors), and the task set and numbers were not extracted. — [arXiv abstract](https://arxiv.org/abs/2407.12514)
- **Chen & Portelance, "Grammar induction pretraining for language modeling in low resource contexts" (BabyLM 2023, strict-small 10M words)** [closeness 3/5]: initialized the LM's token embeddings with terminal embeddings from a compound-PCFG grammar-induction model trained on a subset of the data. Per the BabyLM 2023 findings as surfaced in search, similar improvements appeared with a custom baseline using randomly initialized embeddings, and the findings conclude there is no evidence the grammar-induction step helped. This is a search-snippet attribution; I could not open aclanthology.org from this environment. — [ACL Anthology entry](https://aclanthology.org/2023.conll-babylm.5); [BabyLM 2023 findings](https://arxiv.org/html/2504.08165v1)
- **fastText static embeddings added to BERT-Tiny before MLM pretraining (Springer chapter, 2025)** [closeness 2/5]: reported faster convergence and "significantly" better evaluation accuracy across seven languages. Abstract-level; numbers not verified. — [Springer](https://link.springer.com/chapter/10.1007/978-3-032-02551-7_19)
- **WordBERT (2022)** trained a GloVe-initialized 1.9M-word variant among others. The init effect was not extracted. — [arXiv 2202.12142](https://arxiv.org/abs/2202.12142)
- **Zipfian Whitening (Yokoi et al., NeurIPS 2024, arXiv 2411.00680)** [closeness 1/5]: post-hoc, frequency-weighted (Zipf) PCA whitening of static embeddings improves semantic-similarity tasks. The authors argue that SGNS, WhiteningBERT and headless LMs work partly because they implicitly encode word frequency. This is not about LM training or initialization. — [arXiv 2411.00680](https://arxiv.org/abs/2411.00680)
- **Structural priors for data-efficient language learning (Veitsman et al., arXiv 2609.11505, Sep 2026)** [closeness 1/5]: pre-pretraining on non-language data (music, PCFGs, cellular automata) lowers subsequent LM loss vs random init. "Lower loss does not translate consistently into better downstream linguistic performance," and "transfer from non-language data is less efficient than additional language data." — [arXiv 2609.11505](https://arxiv.org/pdf/2609.11505)
- Older RNN/CNN-era work (2017) found pretrained embeddings "a little better than random … especially considering the speed of learning," but GloVe was worse than random on some tasks. This is from a search summary; numbers not verified. — [arXiv 1711.09160](https://arxiv.org/pdf/1711.09160)
- Searching for SVD/PPMI-initialized transformer LM embeddings returned no direct study. — (negative search result; see Gaps)

### Inferences
- Initialization is a weak competitor to our result. Distributional information entering only through a learned initialization tends to be washed out or to hurt unless carefully scaled, and the BabyLM 2023 case shows how easily an "informed init" gain is explained by the reinitialization itself. Our **random-class control giving nothing** is the right kind of control and already rules out a generic reparameterization effect.
- Our method is not an initialization: the class code is a *persistent tying* (shared row) for the whole run. A useful extra control that maps onto this literature is "exact table initialized at the class row (C[class(w)]) and then untied." If that matches exact+class, the sharing acts only as an init prior. If exact+class stays better, the tying keeps paying through training, as expected in a data-limited regime.

### Gaps
- I found no 2020-2026 paper that reports LM pretraining loss for word2vec/GloVe/SVD/PPMI-initialized *decoder* transformers trained from scratch, with a scale sweep. The question "does it persist at scale" has no direct evidence.
- The Kim et al. 2024 task list and numbers, and the Chen & Portelance score table, were not retrievable (aclanthology.org is blocked here; arXiv abstract only).
- I did not search for "n-gram-informed initialization" in the sense of initializing output biases from unigram log-frequencies. That trick is standard folklore, but I did not verify a citation.

## Q3. Fixed or count-based features inside neural LMs (COUNT, RNNME, Neubig & Dyer, kNN-LM, infini-gram, residual n-gram, factored NLMs, n-gram induction heads)

### Takeaway
Injecting corpus counts into neural LMs reliably helps, and the closest modern analogue to our manipulation is **COUNT (2026)**. COUNT forms an extra *input* embedding as a count-weighted sum of unembedding rows of likely next tokens (orders 1-6). With no learned parameters, it matches transformers trained with 46-89% more compute at 60M-1B scale. Older hybrids (RNNME, Neubig & Dyer 2016) show count features give the largest relative gains for small models, small data and low-frequency words. Output-level fusion (kNN-LM, infini-gram) helps less as the neural model grows.

### Cited Findings
**COUNT: "Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation" (Magnusson, Smith, Koh; arXiv 2610.20456, Oct 2026)** [closeness 4/5]
- Method: a frozen table maps each stored n-gram history to its top-K next tokens and stupid-backoff scores S(w|h) = C(h,w)/C(h), backing off with factor 0.4. The empty history uses unigram frequency. The extra input embedding is f_t = (1/J) Σ_j Σ_k S(w_k|h_{t,j}) · B[w_k], where B is the LM's own unembedding matrix. Then h_t^(0) = f_t + e_t. **No learned parameters are added.** Training uses K=8 and J=6 orders (1-6), and the inputs get embedding amplification √d·LayerNorm. — [COUNT PDF](https://arxiv.org/pdf/2610.20456)
- Scale: OLMo-core ladder 60M-1B backbones at D/N ∈ {10, 20, 40} on Dolma 3. The count table is 17.1 GB for 60M-190M and 797 GB for 370M-1B. — [COUNT](https://arxiv.org/pdf/2610.20456)
- Gains: "standard transformers without COUNT would need **46-89% more compute** to achieve the same language modeling loss," and 6-56% more compute to match downstream task loss. The abstract also cites "as much as an LM with 57% more compute" for 1B. The figure labels by scale show about +89%/+85% at small scale and +46-69% at larger scale. My reading: the compute multiplier does not grow with scale, and the largest multipliers are at the smallest models (figure-read). — [COUNT Fig. 1](https://arxiv.org/pdf/2610.20456)
- COUNT is Pareto-optimal in loss vs learned parameters against learned hashed n-gram embeddings (Over-Encoding/LongCat-style, 2+3-grams, 4 hashes per order). "Even where learned n-gram embeddings produce comparable performance, they do so at the cost of additional learned parameters." — [COUNT](https://arxiv.org/pdf/2610.20456)
- Ablations:
  - Orders 1-6 beat orders 1-3 at every budget (190M).
  - The **unembedding basis beats the input-embedding basis**. The token-embedding basis "still lowers LM loss relative to the standard transformer, but has worse task loss."
  - Late (output) fusion of the same counts gives smaller generalist gains, and activating it during pretraining does not beat inference-only late fusion.
  - Source: [COUNT App. B.1, B.5, B.7](https://arxiv.org/pdf/2610.20456)
- The authors suggest count-based priors can be fit "on even smaller corpora that are too small for parametric learning." This is speculation, not a measured result. — [COUNT conclusion](https://arxiv.org/pdf/2610.20456)

**Neubig & Dyer, "Generalizing and Hybridizing Count-based and Neural LMs" (EMNLP 2016, arXiv 1606.00499)** [closeness 3/5]
- PTB (890K training words, 10K vocab) and ASPEC (2.1M words). LSTM with 200 nodes.
- PTB/ASPEC test PPL: KN 5-gram 140.8/156.5, LSTM 105.9/116.9, **neural/n-gram hybrid (LSTM mixing KN 5-gram distributions + δ, with block dropout) 95.3/104.5 (−10-11% relative)**. Without block dropout the hybrid gets 108.4/130.4, worse than the LSTM: it "assign[s] too much probability mass to the dense count-based distributions."
- Neurally interpolated n-grams using count features plus word representations (CR) slightly beat count-only features (C): 135.2 vs 136.8.
- Hybrids gain most on **low-frequency words** (Fig. 4).
- With counts from more data (WSJ 38.6M words; Gigaword 1.76G words) and the net trained only on PTB, PPL reaches 68.3 (+WSJ) and 63.5 (+GW) with LSTM interpolation.
- Source: [Neubig & Dyer PDF](https://arxiv.org/pdf/1606.00499)

**Mikolov et al., RNNME (RNN + hash-based maximum-entropy n-gram features trained jointly; ASRU 2011)** [closeness 3/5]
- The ME part acts as direct input→output n-gram weights, which "allows the hidden layer to be much smaller." ME models with only n-gram features nearly match modified-KN backoff models. On PTB, the 5-gram ME gets 142.1 vs KN5 141.2. On text8, ME with up to 20-gram features gets 1.55 bpc = RNNME 1.55, vs n-gram 1.64 and HF-MRNN 1.41. These figures come from search snippets of Mikolov's slide and paper PDFs; fit.vut.cz was not reachable for direct verification, and the RNNME-vs-RNN PPL row was not retrieved. — [Mikolov Google talk slides](https://fit.vut.cz/person/imikolov/public/rnnlm/google.pdf); [ASRU 2011 paper](https://www.fit.vut.cz/person/imikolov/public/rnnlm/asru_large_v4.pdf); [char-level paper](https://www.fit.vut.cz/person/imikolov/public/rnnlm/char.pdf)

**Factored Neural LMs (Alexandrescu & Kirchhoff, NAACL 2006)** [closeness 4/5 conceptually; numbers unverified]
- Feeds explicit word features (stems, affixes, and classes such as POS) alongside word identity into a neural LM's input embedding space, "allow[ing] a model to generalize across classes of words bearing the same feature." The tech report says it "significantly reduces perplexity on sparse-data tasks" vs backoff, standard NLMs and factored LMs, with smaller WER gains. This is the nearest pre-transformer precedent for "add a class embedding to the word embedding." — [ACL Anthology N06-2001](https://aclanthology.org/N06-2001/); [UW tech report](https://vannevar.ece.uw.edu/techsite/papers/refer/UWEETR-2006-0014.html)

**Output-level fusion (late fusion)** [closeness 2/5]
- **kNN-LM** (Khandelwal et al., ICLR 2020): WikiText-103 PPL 15.79, a "2.9 point improvement" over the base LM, with no extra training. Domain adaptation works by swapping the datastore. — [arXiv 1911.00172](https://arxiv.org/abs/1911.00172)
- **Infini-gram** (Liu et al., COLM 2024): interpolating an unbounded-n-gram LM with neural LMs reduces perplexity "by up to 73%," even for 70B models. A third-party review says the gain shrinks with model size (GPT-2 117M about 42% vs Llama-2-70B about 12%; unverified against the paper). — [arXiv 2401.17377](https://arxiv.org/abs/2401.17377); [third-party review](https://liner.com/review/infinigram-scaling-unbounded-ngram-language-models-to-trillion-tokens)
- **Residual n-gram learning** (Li, Cai, Xu, Watanabe; Findings EMNLP 2022): the neural LM is trained to fit the residual of an n-gram LM (log-prob added to logits), with gains on LM, MT and summarization and domain adaptation by swapping the n-gram model. Numbers not extracted. — [arXiv 2210.14431](https://arxiv.org/abs/2210.14431)
- COUNT's direct comparison found early (input) fusion beats late fusion for generalist performance. — [COUNT App. B.1](https://arxiv.org/pdf/2610.20456)

**N-gram induction heads for in-context RL (Zisman et al., arXiv 2411.01958, NeurIPS 2024 workshop)** [closeness 1/5]
- A hard-coded n-gram attention layer in an Algorithm-Distillation transformer cuts the needed training transitions by up to 27× and reduces hyperparameter sensitivity. This is in RL, not LM. — [arXiv 2411.01958](https://arxiv.org/html/2411.01958v2)

### Inferences
- **COUNT is the strongest competing explanation and almost a generalization of our method.** Our class code C[class(w)] is a learned 64-row compression of the prefix word's bigram context. COUNT's f_t is a fixed, count-weighted mixture of next-token output embeddings conditioned on the n-gram history. Both inject "what tends to follow this context" into the input, and both help most at small scale. A direct test is a COUNT-style word-level feature: f = Σ_w P̂(next | prefix word) · U[w], or its restriction to the prefix word's bigram row.
  - If that fixed, parameter-free feature reproduces the 0.054 nats/word, the class gain is "statistics injection."
  - If the learned class code beats it, or adds to it, something beyond the statistic (the tying or regularization effect) matters.
- The Neubig & Dyer block-dropout result is a caution. Count features can *hurt* if the network over-relies on them. That suggests checking whether our class gain is robust to dropout on the class code.
- The compute-equivalence framing in COUNT (46-89% at 60M-1B) is in a similar spirit to our "matches 1.24× parameters." Our number is smaller, and that is plausible given we inject only a 64-way partition rather than full next-token distributions (inference).

### Gaps
- RNNME's RNN-vs-RNNME numbers and the Alexandrescu & Kirchhoff perplexity tables could not be verified (hosts blocked: fit.vut.cz, aclanthology.org).
- COUNT's exact per-scale compute multipliers are figure-read. I did not find a COUNT ablation using only order 1-2 (bigram) statistics, which would be the closest match to our classes.
- I found no work that injects *clustered* count statistics (class-level P(next | class)) into a transformer input.

## Q4. Data-limited regimes (BabyLM 2023-2026): distributional or cluster priors, word-class curricula, embedding initialization

### Takeaway
BabyLM evidence for distributional, cluster or word-class priors is weak. Curricula, including POS/word-class-based ones, were mostly null. The one embedding-initialization prior (grammar-induction embeddings) was not distinguishable from a random-reinit control. What worked in BabyLM was architecture (LTG-BERT/ELC-BERT), data augmentation, many epochs and distillation. Nothing like a persistent class-code input feature appears among the winning methods I found.

### Cited Findings
- BabyLM 2023 findings: curriculum learning was the most popular approach (13 teams, 41.9%), and most attempts did not produce consistent improvements across criteria such as surprisal, lexical frequency, length and syntactic complexity. Winners were LTG-BERT-based (ELC-BERT aggregate 0.74 Strict, 0.66 Strict-Small). Contextualizer (0.73 Loose) used data augmentation. The "linguistic bias" category included grammar-induction token embeddings (Chen & Portelance) and simplicity-based vocabulary updates (Thoma et al.). — [BabyLM 2023 findings, arXiv 2504.08165](https://arxiv.org/html/2504.08165v1)
- CLIMB (BabyLM 2023; arXiv 2410.22886) tested vocabulary curricula (unmasking vocabulary gradually) and objective curricula with coarse word-class prediction (3 classes: verb/noun/other, or 10 UPOS from an unsupervised tagger). It beat the official baseline but roughly matched a stronger BabyBERTa-style baseline, and received a negative-results award for finding no broadly helpful approach. — [CLIMB arXiv 2410.22886](https://arxiv.org/html/2410.22886v2); [BabyLM 2023 findings](https://arxiv.org/html/2504.08165v1)
- "Do Syntactic Categories Help in Developmentally Motivated Curriculum Learning for LMs?" (arXiv 2511.08199, BabyLM 2025): mixed results. Curricula on simpler syntactic categories did not transfer, and complex ones sometimes helped other complex categories. Snippet-level. — [arXiv 2511.08199](https://arxiv.org/html/2511.08199v1)
- Chen & Portelance 2023: embedding init from grammar-induction embeddings showed no evidence of benefit over a random-embedding control (see Q2). — [ACL Anthology](https://aclanthology.org/2023.conll-babylm.5)
- Third BabyLM (2025) winners: a diffusion LM, an MoE model, and an RL-based interactive approach. The full methods table was not retrieved. — [BabyLM 2025 findings](https://aclanthology.org/2025.babylm-main.28)
- Structural pre-pretraining (2026) lowers LM loss vs random init but is "less efficient than additional language data." — [arXiv 2609.11505](https://arxiv.org/pdf/2609.11505)

### Inferences
- A persistent, count-derived class code as an input feature appears to be **unexplored in BabyLM**. The nearest entries are curricula (which change the order of the data, not the input) and one-shot initializations (which wash out). This supports novelty against BabyLM. It also means BabyLM offers no prior estimate of the expected gain size.
- BabyLM's track record of null results under strong baselines argues for testing our gain against a tuned baseline, which our 1.24×-parameter-matching comparison partly does.

### Gaps
- I did not obtain the BabyLM 2024 (second) or 2025 (third) findings' full method breakdowns. Searches did not surface any 2024-2026 BabyLM submission that uses word-cluster input features or count-based features.
- Chen & Portelance and other BabyLM score tables were not retrievable (aclanthology.org blocked).

## Q5. Does shared (class) structure beat exact tables when data is limited, and vice versa at scale? (crossover / U-shape evidence; closeness summary)

### Takeaway
The cleanest crossover evidence is classical. Goodman (2001) finds the value of word clustering in n-gram LMs **halves from about 0.2 bits/word (about 0.14 nats) at small training sizes to about 0.1 bits/word (about 0.07 nats) at 284M words**. It also finds clustering is most robust when *interpolated with the exact (unclustered) model*, which is the n-gram analogue of our exact+class combination. Modern lookup-table papers point the same way only indirectly: sharing helps at 340M/30B tokens but vanishes on WikiText PPL at 1B/120B (FactorEngram), and exact whole-word identity gains grow with longer training (MoWE). No neural paper runs a direct data-size sweep of exact vs shared.

### Cited Findings
- **Goodman, "A Bit of Progress in Language Modeling" (2001, arXiv cs/0108005)** [closeness 4/5]:
  - Clustering experiments use WSJ/NAB training sets of 100K, 1M, 10M and about 284M words with a 58K vocabulary.
  - "The value of clustering decreases with training data; at small data sizes, it is about 0.2 bits for the best clustered model; at the largest sizes, it is only about 0.1 bits. Since clustering is a technique for dealing with data sparseness, this is unsurprising."
  - "ibm clustering" interpolates a class model with a normal (exact-word) trigram and is "more robust to poor clusters." "All of the models that use predict clustering and do not interpolate an unclustered trigram are actually worse than the baseline at the smallest training size."
  - Source: [Goodman 2001 PDF](https://arxiv.org/pdf/cs/0108005)
- Goodman also distinguishes **conditional clusters** (clusters of the *context* word, found by minimizing the training perplexity of P(w_i | W_{i−1})) from **predictive clusters** (clusters of the predicted word). The optimal partitions and cluster counts differ; for example, "a" and "an" share a predictive cluster but not a conditional one. Cluster counts are tuned as powers of 2 separately per data size. Automatically derived clusters beat POS tags "at least when there is enough training data." — [Goodman 2001](https://arxiv.org/pdf/cs/0108005)
- Overall, Goodman's combined techniques give a 50% perplexity reduction at 100K words, declining to 41% at 284M words. — [Goodman 2001 abstract](https://arxiv.org/abs/cs/0108005)
- **FactorEngram**: shared-dictionary memory beats dense exact rows clearly at 340M/30B tokens (WikiText 22.32→21.29 vs Engram+unigram). At 1B/120B, FactorEngram's WikiText PPL equals the plain Transformer (15.57) and Engram is 15.60, so the LM-perplexity benefit of both exact and shared memory disappears there, though downstream and NIAH gains persist. — [FactorEngram Table 1](https://arxiv.org/pdf/2609.35578)
- **MoWE**: a larger exact whole-word routing vocabulary helps more "when training for longer" (Figs 4-5). This is consistent with exact identity tables needing more data per row. — [MoWE](https://arxiv.org/pdf/2311.10768)
- **L3**: frequency-proportional allocation (many rows for frequent tokens, 1 for rare) beats uniform allocation. In effect, rare items get coarse, shared-like treatment and frequent ones get fine-grained rows. — [L3](https://arxiv.org/html/2601.21461v2)
- **N-Grammer**: cluster-keyed bigrams beat identity-keyed bigrams at 4K clusters but not at 8K. Coarser sharing was better at a fixed table size. — [N-Grammer Table 1](https://arxiv.org/pdf/2207.06366)
- **Engram U-shape** (related but distinct axis): an optimal split of about 20-25% of sparse parameters to static n-gram memory vs MoE experts. Too much static lookup memory hurts. This is a U-shape over memory vs computation, not over shared vs exact. — [Engram](https://arxiv.org/html/2601.07372v2)
- **Brown clusters vs embeddings** (Turian, Ratinov & Bengio, ACL 2010): Brown clusters, which are bigram-statistics-based hard clusters, were reported to handle rare words better than C&W embeddings in NER/chunking. This is per a course slide deck summary, unverified in the paper. Dhillon et al. 2015 found Brown clusters often competitive with embeddings. — [ACL P10-1040](https://aclanthology.org/P10-1040/); [slides](https://courses.grainger.illinois.edu/ece594/sp2022/Presentations/pres2.pdf); [arXiv 1504.05319](https://pdf.arxiv.org/pdf/1504.05319)
- **Neubig & Dyer**: count-feature hybrids help most on low-frequency words. — [arXiv 1606.00499](https://arxiv.org/pdf/1606.00499)

### Inferences
- **Our setting is exactly where Goodman's evidence says class sharing should matter most.** We use 16M words, between his 10M and 284M points, with conditional clusters of the prefix word built from bigram counts. Our 0.054 nats/word (0.078 bits) in a neural model is below his 0.1-0.2 bits in an n-gram model. That is expected, because a neural LM already shares statistical strength through learned embeddings.
- **Prediction for the running experiment** (inference, not established):
  - The exact 4,096-row prefix-word table alone should recover a good share of the class gain, because the whole-word identity information is new to a 512-BPE model (Over-Encoding/Engram/MoWE logic).
  - Exact+class should beat exact alone by an amount concentrated on **low-frequency prefix words**. This mirrors Goodman's interpolated "ibm clustering," Neubig & Dyer's low-frequency analysis, WordBERT's rare-word gains and Turian's Brown-cluster rare-word result.
  - Expect a crossover: the extra benefit of class tying should shrink with more training words (Goodman, FactorEngram at 120B), while the exact table's benefit grows (MoWE).
- **Suggested controls to separate (a) and (b)**:
  1. A frequency-stratified evaluation of the exact+class minus exact gain, by prefix-word count bucket.
  2. A data-size sweep (e.g., 2M / 4M / 16M / 64M words) to look for the Goodman-style shrinkage.
  3. A COUNT-style parameter-free feature, Σ_w P̂(w_next | prefix word) U[w], to test whether raw bigram statistics alone reproduce the gain.
  4. Class-initialized but untied exact table (init vs tying).
  5. Clusters built from right-context (conditional) vs left-context (predictive) bigram statistics, per Goodman's distinction.
  6. Optionally, vary K (16/64/256/1024) for a U-shape in partition granularity (N-Grammer's 4K vs 8K hint).

### Closeness summary (1-5; 5 = nearly identical to our experiment)
| Item | Year | Mechanism | Scale | Key number | Closeness |
|---|---|---|---|---|---|
| Goodman conditional/ibm clustering | 2001 | Bigram-count clusters of context word, interpolated with exact model (n-gram LM) | 100K-284M words | Clustering worth about 0.2 → 0.1 bits/word as data grows | 4 |
| COUNT | 2026 | Fixed count-weighted unembedding mix added to input | 60M-1B, D/N 10-40 | 46-89% compute-equivalent | 4 |
| N-Grammer | 2022 | Cluster-ID bigram embeddings concatenated at input | 234-343M, C4 about 268B tok | 4K clusters 15.01-15.26 vs token-ID 15.27-15.50 PPL | 4 |
| Factored NLM | 2006 | Class/morph features + word in NNLM input | Small/sparse data | "Significant" PPL reduction (unverified) | 4 |
| FactorEngram | 2026 | Shared-dictionary n-gram + unigram memory | 340M/30B, 1B/120B | −unigram: 21.29→22.74 PPL; Engram+unigram no gain | 3 |
| Engram | 2026 | Hashed 2/3-gram tables, tokenizer compression | 3B-40B, 262B tok | Δval 0.134 at 27B; compression among top components | 3 |
| Over-Encoding | 2025 | Hashed 1/2/3-gram input tables | 151M-7B, 50B-1T tok | 1-gram-only = baseline; −0.12 loss at 1B | 3 |
| MoWE | 2023-24 | Whole-word-ID routed experts | T5 Base/Large, about 1T tok | TQA 24.2→39.4; vocab 32K→1M +about 1-2 F1 | 3 |
| Neubig & Dyer | 2016 | KN distributions mixed into LSTM | PTB 0.9M words | 105.9→95.3 PPL | 3 |
| RNNME | 2011 | Hashed ME n-gram features + RNN | PTB, Broadcast News | ME5 142.1 vs KN5 141.2 (snippet) | 3 |
| Chen & Portelance | 2023 | Grammar-induction embedding init | BabyLM 10M | No gain over random-init control (snippet) | 3 |
| TN-gram | 2026 | Shared CP factors across n-gram orders | About 3B tok, 9-18 layers | BPB 1.209 vs 1.208 vs Engram | 2 |
| L3 | 2026 | Frequency-allocated per-token embedding sets | 800M-2.6B, 10-30B tok | PPL 22.02→20.23 (800M) | 2 |
| STEM | 2026 | Token-indexed FFN up-proj table | 350M-1B | About 3-4% acc (unverified) | 2 |
| Kim et al. init | 2024 | GloVe/T5/BERT init of transformer embeddings | Not extracted | GloVe worse than random unless rescaled | 2 |
| kNN-LM / infini-gram / residual n-gram | 2020-24 | Output-level fusion | Up to 70B | 18.65→15.79; up to 73% PPL reduction | 2 |
| WordBERT | 2022 | Whole-word vocabulary BERT | BERT-scale | Gains on rare words (abstract) | 2 |
| BabyLM curricula (CLIMB, syntactic cats.) | 2023-25 | Word-class curricula/objectives | 10M/100M words | Mostly null | 1-2 |
| Zipfian whitening | 2024 | Post-hoc frequency-weighted whitening | Static embeddings | Not LM training | 1 |
| Structural priors | 2026 | Non-language pre-pretraining | Multilingual small | Lower loss, less efficient than language data | 1 |
| N-gram induction heads | 2024 | Hard-coded n-gram attention (RL) | Grid/pixel RL | Up to 27× less data | 1 |

### Gaps
- No neural-LM paper found sweeps data size to compare exact identity tables vs shared/clustered tables. The crossover claim rests on n-gram-era evidence (Goodman) plus indirect modern hints. A direct neural U-shape or crossover result is absent from what I found, so our proposed sweep would be new evidence.
- Goodman's per-size clustering numbers are in figures (Figs. 5-6). I report only the text's "about 0.2 vs about 0.1 bits." Which "small" size the 0.2 refers to (1M vs 10M) is not stated in the quoted sentence.
- The Turian 2010 rare-word claim is from secondary slides; the paper's own tables were not checked.
- Network blocks: aclanthology.org, ar5iv.labs.arxiv.org and www.fit.vut.cz were unreachable from this session. Primary tables for Chen & Portelance, Alexandrescu & Kirchhoff and RNNME are therefore unverified.
