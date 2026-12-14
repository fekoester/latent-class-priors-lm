# Semantic vs random grouping in shared or compositional embeddings: prior controlled evidence

Scope: experiments that compare semantic, distributional or learned grouping against random grouping or random hashing with matched parameters, for embeddings, IDs, or class factorizations. Each is rated for closeness (1-5) to our setup: an input-side additive class embedding C[class(w)] in a small transformer LM; real distributional classes (K=64) vs a random permutation with the same K and class sizes; LM loss.

Verification legend: **[V]** means I read the number in the primary paper's text or table (PDF text extracted). **[S]** means it comes from a search snippet or secondary source, primary not accessible. **[I]** marks my inference.

Network note: papers.nips.cc, proceedings.neurips.cc, cs.toronto.edu, cs.utoronto.ca, ar5iv, ijcai.org, proceedings.mlr.press and springeropen.com were blocked in this session. So Mnih & Hinton 2009, Morin & Bengio 2005 and Shi et al. 2013 could not be read in the primary text.

---

## Q1. N-Grammer (Roy et al. 2022): clustered-ID bigrams vs raw-ID bigrams

### Takeaway
N-Grammer does include a raw-ID control: bigrams of raw unigram IDs, randomly hashed into the same 196K bigram table. The clustered version (online k-means / product quantization of the input embeddings, 4K or 8K clusters) wins in most cells. The margins are small (0.1-0.5 PPL at PPL about 15), not monotone, and come from single runs with no seeds or variance reported. It is weak evidence that semantic grouping matters. Closeness: **3/5**. It is input-side and LM loss, but the grouping feeds bigram embeddings rather than a unigram class embedding, and the control is raw IDs with random hashing, not size-matched random classes.

### Cited Findings
- Setup [V]: 16-layer, 8-head, d_model=1024 Transformer on C4, batch 256, seq len 1024, 1M steps, TPU-v3. A bigram ID is formed from the cluster IDs of the current and previous token (z_i + k*z_{i-1}). It is then hashed per head by universal hashing into a bigram vocabulary v. The bigram embedding is layer-normalized and concatenated to the unigram embedding. — [Roy et al. 2022, arXiv 2207.06366](https://arxiv.org/pdf/2207.06366)
- Table 1 test perplexity on C4 [V]. Baselines: Transformer 15.32 (234M), Transformer-L 14.70 (284M), Primer 15.10, Primer-L 15.01. With bigram vocab 196K and bigram dim at 12.5% / 25% / 50% of model dim:
  - **Raw-ID bigrams (no clusters):** 15.36 / 15.27 / 15.50 (246M / 259M / 284M params)
  - **4K clusters:** 15.26 / 15.07 / 15.01
  - **8K clusters:** 15.58 / 15.44 / 15.01
  - With 393K vocab and 8K clusters: 15.32 / 15.97 / 14.79. The 14.79 run (343M params) is the paper's best model. — [Roy et al. 2022](https://arxiv.org/pdf/2207.06366)
- The authors describe the raw-ID variant as one where "the modulo hashing scheme ... is random and independent of the content of the actual uni-gram embeddings." They motivate clustering as letting similar unigrams "share the same code-word embedding based on similarity". [V] — [Roy et al. 2022](https://arxiv.org/pdf/2207.06366)
- Seeds: the extracted text never mentions seeds, standard deviations or confidence intervals. [V, by absence] — [Roy et al. 2022](https://arxiv.org/pdf/2207.06366)
- Qualitative check [V]: Table 4 shows clusters (8 heads, 8192 clusters) with thematic groupings such as arts and entertainment. — [Roy et al. 2022](https://arxiv.org/pdf/2207.06366)

### Inferences
- [I] Against raw-ID bigrams at 196K, 4K clusters win at all three widths (by 0.10 / 0.20 / 0.49 PPL). 8K clusters lose at 12.5% and 25% and win only at 50%. With one run per cell, the "clusters beat raw IDs" claim is not statistically established.
- [I] The raw-ID control in N-Grammer is not parameter-equivalent random *grouping* of unigrams. It hashes about 1B raw bigrams into 196K rows, so it has far more collisions than the cluster version, which hashes 16M-64M cluster bigrams. It mixes two variables: semantic sharing and collision rate. Our random-permutation control is cleaner.

### Gaps
- No seeds or variance. No random-cluster (size-matched) control. No unigram-only cluster embedding (the analogue of our design) was tested.

---

## Q2. Recommender "semantic IDs" and generative-retrieval docids vs random IDs

### Takeaway
This literature most often and most directly shows "semantic beats random with matched cardinality". TIGER (2023) and the P5 indexing study (2023) show large gains of semantic IDs over random IDs. Singh et al. (YouTube) and Zheng et al. (Meta) show semantic collisions beat random-hash collisions at equal table size, with gains concentrated on new and tail items. Two caveats echo our d=64 result. Mei et al. (RecSys 2025) find the semantic-vs-random gap shrinks with larger codebooks and **vanishes when other semantic side features are present**. DSI shows mixed rankings that depend on scale. Closeness: mostly **2/5**, with a different domain, target-side IDs and retrieval metrics. Singh, Zheng and Mei are **2-3/5**, since there the ID tokens are *input* embedding features with matched table size.

### Cited Findings
- **TIGER** (Rajput et al., NeurIPS 2023), Table 2 [V], Recall@5 / NDCG@5 / Recall@10 / NDCG@10:
  - Sports: Random ID 0.007 / 0.005 / 0.0116 / 0.0063; LSH SID 0.0215 / 0.0146 / 0.0321 / 0.0180; RQ-VAE SID 0.0264 / 0.0181 / 0.0400 / 0.0225
  - Beauty: Random 0.0296 / 0.0205 / 0.0434 / 0.0250; LSH 0.0379 / 0.0259 / 0.0533 / 0.0309; RQ-VAE 0.0454 / 0.0321 / 0.0648 / 0.0384
  - Toys: Random 0.0362 / 0.0270 / 0.0448 / 0.0298; LSH 0.0412 / 0.0299 / 0.0566 / 0.0349; RQ-VAE 0.0521 / 0.0371 / 0.0712 / 0.0432
  - The Random ID baseline uses m=4 codewords drawn uniformly from K=255 per item, "to make the cardinality similar to RQ-VAE Semantic IDs". So it is a matched random code. LSH (8 random hyperplanes × 4) uses the same content embedding with random projection, and it lands between random and learned. Seeds: Table 9 gives 3 seeds for TIGER only, e.g. Beauty R@5 0.0441 ± 0.00069. The random and LSH rows have no reported variance, but their gaps are far larger than TIGER's SE. — [Rajput et al. 2023, arXiv 2305.05065](https://arxiv.org/pdf/2305.05065)
- **P5 item indexing** (Hua et al., SIGIR-AP 2023), Table 4 [V]. Random Indexing (RID) assigns a random integer, tokenized into SentencePiece pieces, so random items share sub-tokens arbitrarily. Amazon Beauty HR@5 / NDCG@5 / HR@10 / NDCG@10:
  - RID 0.0213 / 0.0178 / 0.0479 / 0.0277
  - Sequential indexing (SID, co-occurrence-based) 0.0430 / 0.0288 / 0.0602 / 0.0368
  - Collaborative indexing (CID, spectral clustering on co-occurrence) 0.0489 / 0.0318 / 0.0680 / 0.0357
  - Semantic indexing (SemID, category tree) 0.0433 / 0.0299 / 0.0652 / 0.0370
  - On Sports, RID HR@5 is 0.0208 vs CID 0.0313. On Yelp, RID (0.0225) is *not* worst: SID 0.0346 is better, but SemID 0.0202 is worse than RID. Semantic metadata grouping does not always beat random. — [Hua et al. 2023, arXiv 2305.06569](https://arxiv.org/pdf/2305.06569)
- **DSI** (Tay et al., NeurIPS 2022), Table 2 Hits@1 [V], for Base 250M / Large 800M / XL 3B / XXL 11B:
  - NQ10K: Atomic 13.0 / 31.3 / 40.1 / 39.4; Naive string 28.1 / 34.7 / 44.7 / 46.7; Semantic string (hierarchical k-means on BERT embeddings) 33.9 / 37.5 / 41.9 / 48.5
  - NQ320K: Atomic 20.7 / 11.6 / 28.1 / 24.0; Naive 6.7 / 13.3 / 16.7 / 23.8; Semantic 27.4 / 35.6 / 39.1 / 40.4
  - On NQ100K, semantic does *not* win: XXL Atomic 25.3, Naive 27.5, Semantic 26.9.
  - The authors conclude "it seems imperative to use semantic identifiers if possible". They also say atomic IDs are unstable, with "high variance" and "intermittent non-convergence", and are best zero-shot. Naive string IDs are arbitrary integers whose sub-token sharing is effectively random. — [Tay et al. 2022, arXiv 2202.06991](https://arxiv.org/pdf/2202.06991v3)
- **Better Generalization with Semantic IDs** (Singh et al., YouTube ranking, 2023/2024) [V for setup, S for headline]:
  - Baseline is random hashing of video IDs with an 8K-row table in the figure comparisons, while production uses O(10M) buckets. SID uses RQ-VAE with L=8 and K=2048, adapted as Unigram-SID (8×K rows), Bigram-SID (4×K² rows) or SentencePiece-SID.
  - Results are given only as bar charts, as % change in CTR AUC vs random hashing; "0.1% change in CTR AUC is considered significant".
  - Qualitative: without user history, unigram and bigram SIDs give *worse* overall CTR than random hashing. With user history they are "much better". SPM-SID wins at large tables, while n-gram SIDs have a slight edge at small tables. — [Singh et al., arXiv 2306.08121v2](https://arxiv.org/html/2306.08121v2)
  - The abstract claims "semantically meaningful collisions are superior to random hashing, given comparable model capacity" [S]. — [search summary of arXiv 2306.08121](https://arxiv.org/pdf/2306.08121)
- **Meta ads ranking, SemID prefix-ngram vs random hashing** (Zheng et al. 2025), Table 3(a), eval NE (lower is better) [V via HTML]:
  - RH and SemID share a table size with average collision factor 3; IE is one row per item.
  - All items: RH 0.82663, IE 0.82645, SemID 0.82621 (−0.05% vs RH)
  - New items: RH 0.83524, IE 0.83453, SemID 0.83180 (−0.41%)
  - Head: 0.80105 vs 0.80108 (neutral)
  - Tail: 0.83904 vs 0.83872 (−0.04%)
  - Parameterization matters: the hierarchical prefix-ngram gives train NE gains of −0.14% to −0.215%, vs −0.028% for a plain trigram. There is no size-matched random-*clustering* ablation, only random hashing. — [Zheng et al. 2025, arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- **Semantic IDs for Music Recommendation** (Mei et al., RecSys 2025) [V via HTML, text only, numbers in figures]:
  - "v0" random IDs vs "v1" trained RQ-VAE semantic IDs replace the song embedding, at fixed codebook size k and dimension h.
  - Song-only: semantic beats random, but "this gap in performance decreases with higher codebook sizes". The authors note that with no collisions v0 and v1 are equivalent.
  - When the song is also represented by artist and genre embeddings, there is "virtually no difference between 'v0' and 'v1'".
  - Genre/artist-only is about 10% worse, a benefit the authors say "may be caused by improved model regularization".
  - Up to about 99% (Spotify) and 75% (Pandora) parameter reduction. — [Mei et al. 2025, arXiv 2507.18800](https://arxiv.org/html/2507.18800v1)
- Discrete-diffusion sequential recsys (2024): models using Random ID "even underperform compared to SASRec ... rather than blending unrelated embeddings" [S]. — [arXiv 2410.23994 (search snippet)](https://arxiv.org/pdf/2410.23994)

### Inferences
- [I] Across TIGER, P5-indexing, Singh, Zheng and Mei, the consistent pattern is that semantic sharing helps where per-item data is scarce (cold-start, tail, small codebooks with many collisions). It does not help on head items or once other semantic side information covers the same function. This parallels our case: the class embedding helps most for rarely seen words, and a random class gives no transferable information.
- [I] Mei et al.'s finding that semantic ≈ random once artist and genre embeddings are present suggests a prediction for us. If the model can already infer word identity well (larger d, more data), class semantics may matter less. Our data shows the opposite trend for random classes: they help at d=64, not at d=128.

### Gaps
- None of these report multi-seed variance for the random arm, except implicitly via the size of the gaps.
- Singh et al. numbers exist only as bar charts.
- The 2026 SID reproducibility study (arXiv 2609.24430) abstract does not mention a random-ID arm. I did not read its full text. — [arXiv 2609.24430](https://arxiv.org/abs/2609.24430)

---

## Q3. Class-based softmax and hierarchical softmax: semantic vs random or frequency classes and trees

### Takeaway
For output factorizations the evidence is mixed. Mnih & Hinton found a random tree much worse than feature-learned trees (PPL 151.2 vs 131.3/127.0, flat LBL 117.0). Zweig & Makarychev found frequency-binned classes 6-14% worse than likelihood (Brown/exchange) classes. But Jernite et al. (ICML 2017) found a *random* tree **better** than a tree from clustering FastText embeddings (160 vs 212 PPL). So "semantic" grouping derived from the wrong similarity can be worse than random for output factorization. Closeness: **2/5**, because these are output-side factorizations rather than additive input features.

### Cited Findings
- **Mnih & Hinton, "A Scalable Hierarchical Distributed Language Model"** (NIPS 2008, often cited as 2009). HLBL on AP News (~18K vocab), test PPL: random tree 151.2, balanced feature-based tree 131.3, adaptive tree 127.0, non-hierarchical LBL 117.0. The training procedure starts from a random tree, then rebuilds it by clustering the learned word representations. [S: numbers from a search summary of Hinton's CSC2515 lecture notes and the paper; primary PDF host blocked. I also recall that the best overlapping tree was about 112, below the LBL, but could not verify.] — [Mnih & Hinton, NIPS 2008](https://papers.nips.cc/paper/2008/hash/1e056d2b0ebd5c878c550da6ac5d3724-Abstract.html); [Hinton lecture notes lm_intro.pdf](https://www.cs.toronto.edu/~hinton/csc2515/notes/lm_intro.pdf)
- The same search summary claimed the random-tree penalty holds across feature dimensionality 25-100, "with the gap narrowing as dimensionality grows". [S, unverified, treat with caution] — [Mnih & Hinton PDF (blocked)](https://www.cs.utoronto.ca/~hinton/absps/andriytree.pdf)
- **Morin & Bengio 2005.** The hierarchy came from the WordNet IS-A taxonomy, binarized. Speedup was about 200×, but it performed "considerably worse than the non-hierarchical model". No random-tree control was found. [S] — [Morin & Bengio, AISTATS 2005](https://proceedings.mlr.press/r5/morin05a.html)
- **Jernite, Choromanska & Sontag, "Simultaneous Learning of Trees and Representations"** (ICML 2017), Table 2 [V], Gutenberg LM, 65-ary depth-3 hierarchical softmax, test PPL:
  - Clustering Tree (hierarchical clustering of FastText embeddings) 212
  - Random Tree 160
  - Flat softmax 149
  - Learned tree 148
  - "for all hyper-parameter settings, this tree structure did worse than a random one." The authors conjecture that the deepest node decisions become very hard when siblings are similar. — [Jernite et al., arXiv 1610.04658](https://arxiv.org/pdf/1610.04658)
- **Zweig & Makarychev, "Speed Regularization and Optimality in Word Classing"** (ICASSP 2013, Microsoft) [V]:
  - Table 2, RNN-LM with class-factorized output (100 classes for Treebank, 200 for the others), PPL for Freq / Povey (sqrt-frequency) / Optimal-speed / Likelihood / LL+Reg:
    - Treebank 133 / 136 / 132 / **125** / 126
    - Wikipedia 142 / 143 / 143 / **132** / 132
    - AFP 60.7 / 60.7 / 61.4 / **54.5** / 55.5
  - Table 4, Model M, a class-based exponential LM where classes enter as *features* and the class factorization: Treebank Freq 154 vs LL 135, Wikipedia 182 vs 157, AFP 72.3 vs 62.7.
  - The likelihood objective is the Brown class-bigram objective, optimized by exchange. Frequency classing "degrade[s] the perplexity ... by 5-10%". — [Zweig & Makarychev, SpeedReg-K.pdf](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/SpeedReg-K.pdf)
- **Shi, Zhang, Liu & Johnson, "RNN language model with word clustering and class-based output layer"** (EURASIP JASMP 2013). Brown-clustered output classes improve convergence, PPL and WER over frequency classes. Frequency-based classes "depend severely on frequency distribution ... leading to unsatisfactory clustering results". Exact Table 1 numbers not retrieved. [S] — [Shi et al. 2013 (UKY record)](https://scholars.uky.edu/en/publications/rnn-language-model-with-word-clustering-and-class-based-output-la/)
- Cambridge CUED-RNNLM (ICASSP 2015) notes Brown classing improved PPL over frequency-based classes [S]. — [CUED ICASSP2015](https://mi.eng.cam.ac.uk/projects/cued-rnnlm/papers/ICASSP2015-rnnlm-extend.pdf)

### Inferences
- [I] Frequency classes are not random, but they are semantically uninformative about the next word. So Zweig & Makarychev's Freq vs LL comparison (~6% PPL for RNN, ~12-14% for Model M) is the cleanest controlled "distributional classes vs non-semantic classes of matched K" result in classic LM. Model M is the closest classic analogue to our design, because classes are used as features.
- [I] The Jernite counterexample matters when we position our work. "Semantic" grouping is not automatically better. What matters is that the grouping is *distributional* in the sense relevant to the prediction (Brown/exchange bigram classes, or learned trees), not just embedding-similarity clusters. Our classes are bigram-distributional, which matches the side of the literature where grouping helps.

### Gaps
- I found no paper that runs *uniformly random* (size-matched) classes in a Mikolov-style class-factorized RNNLM output with reported PPL.
- The "Shi et al. random classes" and "Speeding up neural LMs with class decomposition" papers the brief mentions could not be located or verified. They may not exist under those titles.
- Mikolov et al. 2011 ("Extensions of RNN LM") frequency binning was not fetched. It is described only through Zweig & Makarychev.

---

## Q4. Hash, compositional and quotient-remainder embeddings: learned or semantic grouping vs random hashing

### Takeaway
The cleanest LM result is KD encoding (Chen, Min & Sun, ICML 2018) on PTB. Random discrete codes nearly match a full embedding for a *small* LSTM (115.79 vs 114.53 PPL) but are far worse for medium and large models (104.12 vs 83.38; 98.38 vs 78.71). Learned codes match or beat full embeddings at all sizes. This is a capacity × random-grouping interaction, opposite in sign to ours but in the same spirit. In recsys, learned or semantic collision schemes (Learning to Collide, CCE) beat random hashing, though the reported margins are often modest. Closeness: KD codes **3/5**, the others **1-2/5**.

### Cited Findings
- **KD encoding** (Chen, Min & Sun, ICML 2018), Table 5, PTB test PPL [V]. Each word gets a D-dim code over K symbols, and the embedding is composed from code embeddings; this *replaces* the word table.
  - Full embedding: Small 114.53, Medium 83.38, Large 78.71
  - **Random code:** 115.79 / 104.12 / 98.38
  - Pre-trained code: 107.95 / 84.92 / 80.69
  - Learned end-to-end with distillation guidance: 107.77 / 83.11 / 77.72
  - Authors: "both random codes as well as pre-trained codes are suboptimal ... not (fully) adaptive to the target tasks". — [Chen et al. 2018, arXiv 1806.09464](https://arxiv.org/pdf/1806.09464)
- **Learning to Collide** (Ghaemmaghami et al. 2022). Learned hash mappings that make semantically similar IDs collide, based on access frequency plus a learned low-dimensional embedding. They are the most effective, but the improvement over the hashing trick is described as "small". Exact numbers not retrieved. [S] — [arXiv 2203.15837](https://arxiv.org/pdf/2203.15837)
- **CCE, "Clustering the Sketch"** (Tsang & Ahle, NeurIPS 2023). Hash, train, cluster the embeddings, re-hash. The authors claim it beats other compression methods on Criteo and matches full DLRM loss at 8,500× fewer parameters. Their blog says previous compressed-training methods "were not significantly better than just using the hashing trick". This is author-reported, not independently replicated. [S] — [arXiv 2210.05974](https://arxiv.org/abs/2210.05974v3); [project page](https://thomasahle.com/cce)
- **Clustered Embedding Learning** (Chen et al. 2023): +0.6% AUC on a business dataset with a 2650× smaller table, via dynamic data-driven clustering of users and items. The abstract shows no direct random-hash comparison. [V abstract] — [arXiv 2302.01478](https://arxiv.org/abs/2302.01478)
- **Engram** (DeepSeek, Jan 2026), hashed 2/3-gram memory for LLMs. A "tokenizer compression" step maps raw token IDs to canonical IDs (NFKC, lowercasing; 23% effective vocab reduction for a 128K tokenizer) before hashing, which is a semantic pre-grouping. Removing it is among the "largest regressions in validation loss" in their ablation (3B MoE, 100B tokens; reference val loss 1.768 vs MoE baseline 1.808). Exact ablation values exist only in a figure. [V via HTML text] — [arXiv 2601.07372](https://arxiv.org/html/2601.07372v1)

### Inferences
- [I] KD encoding shows random sharing is nearly free at low capacity and costly at high capacity when it *replaces* identity. In our *additive* design, identity is kept, so random classes cannot hurt much. At low capacity (d=64) they may add useful extra free parameters (a second, coarse, randomly tied embedding acts like a small hashing ensemble), and at d=128 the identity embedding is sufficient. This would explain "random helps at d=64 but not at d=128". It is an inference only.
- [I] Engram's canonicalization is a close modern LLM analogue (input-side semantic merging before an added embedding). But it has no random-merge control and no published numbers.

### Gaps
- No full DHE (Kang et al. KDD 2021) or QR-trick (Shi et al. KDD 2020) comparison against semantic grouping was retrieved. Both use random hashes by design.
- I did not find a "semantic hashing for recommendation embeddings" paper with a size-matched random-group control and numbers.

---

## Q5. LM and NLP work where a random-cluster or random-feature control showed that the gain comes from semantic content

### Takeaway
The closest prior result is a **2026 diffusion-LM paper** (Ollu & Komodakis). Its explicit random-cluster control (a frozen uniform random token→cluster map, "matched to our clustering in every non-semantic respect") "recovers none of the gain" of k-means token clusters (n=16, LM1B, ~135M DiT). The authors conclude "cluster semantics matter". It is qualitatively the same claim as ours, but in a different architecture with coarse numbers (figure only). At document level, C-BTM (2023) finds random-cluster experts underperform even the dense baseline. Classic input-feature work (factored NLMs, linguistic features in NMT) shows gains from POS or class factors but generally **lacks random-feature controls**. A cautionary negative control: trivial (non-syntactic) trees match parse trees in tree-LSTMs (Shi et al. 2018).

### Cited Findings
- **Ollu & Komodakis, "Denoising Hierarchical Representations: Joint Continuous Diffusion for Language Modeling"** (arXiv 2610.08738, Oct 2026) [V via HTML text].
  - Setup: clusters from k-means over pretrained token embeddings form a coarse modality, jointly denoised (H-CoBit / H-FLM). 12-layer DiT, hidden 768, ~134.6M params, LM1B, 100K steps, n=16 clusters.
  - Random control Γ_rand: drawn "uniformly at random over 𝒞^𝒱, independently of the embeddings", frozen, "matched to our clustering in every non-semantic respect". It is "balanced by construction", but matched cluster sizes are not stated.
  - Result: the random-cluster GenPPL-vs-entropy frontier "is intertwined with that of the baseline", while semantic clusters shift it right. The random map "recovers none of the gain". Exact numbers only in Fig. 5a. Seeds not stated.
  - **Closeness 3-4/5**: token-level clusters with a matched random control in an LM, but diffusion generation and GenPPL rather than AR input embeddings and NLL.
  — [arXiv 2610.08738](https://arxiv.org/html/2610.08738)
- **C-BTM** (Gururangan et al. 2023), document-level k-means clusters for expert LMs on C4 [V]. "Training experts on random clusters underperforms even the dense, single cluster model ... Random clusters become more harmful as the cluster count grows" (Fig. 13; 8 and 32 random clusters vs 1 cluster). Balanced clusters beat unbalanced ones. **Closeness 1-2/5.** — [arXiv 2303.14177](https://arxiv.org/pdf/2303.14177)
- **Factored neural LMs** (Alexandrescu & Kirchhoff, NAACL 2006). POS or class factors are used as *input* features only, "allow[ing] a model to generalize across classes of words", and significantly reduce perplexity on sparse-data tasks. No random-factor control was found. [S] **Closeness 3/5 on design, 0 on control.** — [ACL N06-2001](https://aclanthology.org/N06-2001.pdf)
- **Factored RNNLM** (Wu et al., COLING 2012). Stem, lemma and POS input factors improve PPL and WER. No random control found. [S] — [Wu et al. 2012](https://aclanthology.org/www.mt-archive.info/10/Coling-2012-Wu-2.pdf)
- **Code-switched RNNLM** (arXiv 1809.01962). POS tags plus 70 Brown clusters as input features, with the largest PPL reduction when combined. Confounded with language-ID features, and no random control. [S] — [arXiv 1809.01962](https://arxiv.org/pdf/1809.01962)
- **Sennrich & Haddow 2016**, "Linguistic Input Features Improve NMT". Features improve PPL, BLEU and chrF3. No random-feature control is evident. [S] — [arXiv 1606.02892](https://arxiv.org/pdf/1606.02892)
- A 2024 low-resource NMT study used a dummy tag (DUM, identical for every word) as a no-information control against POS tags [S, numbers not retrieved]. — [arXiv 2401.16078](https://arxiv.org/pdf/2401.16078v1)
- **Negative control in the other direction: Shi, Zhou, Chen & Li, "On Tree-Based Neural Sentence Modeling"** (EMNLP 2018). Balanced, left- or right-branching trivial trees give "competitive or even better results on all of the ten downstream tasks" than syntactic parse trees. Syntax "may not be the main contributor". [S] — [ACL D18-1492](https://aclanthology.org/D18-1492/)
- Kumar et al. (AAAI) product-quantized transformer NMT embeddings beat full embeddings by 1.2 BLEU (En→Fr). A random embedding matrix drops about 1 BLEU (snippet truncated). [S] — [AAAI 21340](https://ojs.aaai.org/index.php/AAAI/article/view/21340/21089)

### Inferences
- [I] I found no prior AR-LM paper that adds a unigram word-class embedding at the input and runs a size-matched random-permutation class control with multi-width results. The 2026 diffusion paper is the nearest. N-Grammer is the nearest AR one but has a weaker control.
- [I] The Shi 2018 result is the canonical example of why such controls matter. Without one, a gain from adding structure can be wrongly credited to its linguistic content.

### Gaps
- I could not find BabyLM papers with POS-tag inputs and random-tag controls. They may exist; my search was not exhaustive.
- Exact numbers for the 2026 random-cluster control are only in a figure.

---

## Q6. Does random grouping help at small capacity (regularization or extra parameters) but not at larger capacity?

### Takeaway
Several sources show that the random-vs-semantic gap, or the cost of random sharing, depends on capacity and collision rate. None shows exactly our pattern (random additive classes give about half the gain at d=64 and zero at d=128). KD codes show random sharing is nearly harmless at small LSTM size and harmful at large. Mei et al. show the semantic-vs-random gap shrinks as the codebook grows, and attribute some gains to regularization. A 2026 Engram follow-up suggests random hash collisions act as soft-cluster regularization in a data-scarce 125M LM, though this is correlational.

### Cited Findings
- KD encoding PTB [V]: random code vs full embedding is +1.26 PPL for the Small model (115.79 vs 114.53) but +20.7 (Medium, 104.12 vs 83.38) and +19.7 (Large, 98.38 vs 78.71). — [Chen et al. 2018](https://arxiv.org/pdf/1806.09464)
- Mei et al. 2025 [V text]:
  - The semantic-vs-random ID gap "decreases with higher codebook sizes", and with no collisions v0 = v1.
  - With extra semantic embeddings (artist, genre) the gap disappears.
  - The authors attribute part of the gain to "improved model regularization".
  — [arXiv 2507.18800](https://arxiv.org/html/2507.18800v1)
- Collision-free hot tier for Engram-style memory (arXiv 2601.16531, single author, Jan 2026) [V via HTML]:
  - Setup: 125M GPT-2-style model, ~82M FineWeb-Edu tokens, 2 seeds.
  - Removing collisions for frequent n-grams gives val loss 4.4799 ± 0.0123 vs 4.4809 ± 0.0082 for iso-parameter random hashing, which is not significant.
  - The authors hypothesize that collisions act "like soft clustering" and limit overfitting, but call it correlational and data-scarce-specific.
  — [arXiv 2601.16531](https://arxiv.org/html/2601.16531v1)
- Singh et al.: at small embedding tables, n-gram SIDs slightly beat SPM-SIDs; SPM wins at large tables [V text]. — [arXiv 2306.08121v2](https://arxiv.org/html/2306.08121v2)
- Mnih & Hinton: random-tree gap reportedly narrows with larger feature dimension [S, unverified]. — [NIPS 2008](https://papers.nips.cc/paper/2008/hash/1e056d2b0ebd5c878c550da6ac5d3724-Abstract.html)

### Inferences
- [I] A plausible account of our d=64 random-class gain is that an additive random class embedding works as a second, coarse, hashed embedding. That adds free capacity and an ensemble or regularizing effect when the identity embedding is capacity-limited, much like multi-hash embeddings. At d=128 this capacity is not the bottleneck, so only the semantic part of the signal remains. This is untested in the literature for additive word-class features. It is worth checking with a d=64 control that adds the same parameter count to the token embedding (e.g. a wider or extra embedding without tying).

### Gaps
- I found no source that sweeps model width with a random-group additive feature in an LM.

---

## Q7. Overall: has "semantic grouping matters, random grouping with identical parameters does not" been shown before? Ranked list by closeness

### Takeaway
The general principle has been shown many times: semantic or learned grouping beats random grouping or hashing at matched cardinality. This holds strongly in generative recommendation (TIGER, P5 indexing), in recsys input embeddings (YouTube, Meta, music), in output tree factorizations (Mnih & Hinton), in compositional word codes (KD encoding) and in expert-LM data clustering (C-BTM). Very recently it was also shown for token clusters in a diffusion LM (2026). I found **no prior work** that tests our specific configuration: an additive input-side distributional word-class embedding in an AR transformer LM, with a size-matched random-permutation control, train-split-only classes, a width sweep, and a parameter-matched plain-model equivalence (1.24×). Counter-evidence also exists: Jernite 2017, where a random tree beats an embedding-clustered tree; Mei 2025, where the gap vanishes given other semantic features; and DSI on NQ100K and Hua on Yelp. So "semantic beats random" depends on the kind of semantics, and our control is genuinely informative rather than a foregone conclusion.

### Cited Findings (ranked by closeness to our experiment; 5 = same design)
1. **Ollu & Komodakis 2026**: k-means token clusters vs frozen uniform random map, diffusion LM, LM1B, ~135M. Random "recovers none of the gain". Closeness **3.5**. — [arXiv 2610.08738](https://arxiv.org/html/2610.08738)
2. **N-Grammer, Roy et al. 2022**: cluster-ID bigrams vs raw-ID hashed bigrams as input features, C4, 16L, 1M steps, single runs. Mixed: 4K clusters beat raw at every width by 0.1-0.5 PPL; 8K clusters only at 50%. Closeness **3**. — [arXiv 2207.06366](https://arxiv.org/pdf/2207.06366)
3. **KD encoding, Chen et al. 2018**: random vs learned compositional word codes, PTB LSTM. Random about +20 PPL at medium and large, ~+1 at small. Closeness **3**. — [arXiv 1806.09464](https://arxiv.org/pdf/1806.09464)
4. **Zweig & Makarychev 2013**: frequency vs likelihood (Brown/exchange) classes. RNN-LM output: 133→125 PTB. Model M with class features: 154→135. Closeness **2.5**. — [SpeedReg-K.pdf](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/SpeedReg-K.pdf)
5. **Factored NLMs, Alexandrescu & Kirchhoff 2006; Wu et al. 2012**: class or POS input factors help, but there is no random control. Closeness **2.5** (design 3, control 0). — [N06-2001](https://aclanthology.org/N06-2001.pdf)
6. **Mei et al. 2025, music**: random vs semantic IDs as input embeddings. The gap shrinks with codebook size and vanishes with other side features. Closeness **2.5**. — [arXiv 2507.18800](https://arxiv.org/html/2507.18800v1)
7. **Singh et al. 2023/24, YouTube**: SID vs random hashing for input ID embeddings at comparable capacity. Closeness **2.5**. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)
8. **Zheng et al. 2025, Meta**: SemID prefix-ngram vs random hashing at the same collision factor. NE −0.05% overall, −0.41% on new items. Closeness **2**. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
9. **Mnih & Hinton 2008/09**: random tree 151.2 vs learned trees 131.3/127.0 PPL (LBL 117.0) [S]. Closeness **2**. — [NIPS 2008](https://papers.nips.cc/paper/2008/hash/1e056d2b0ebd5c878c550da6ac5d3724-Abstract.html)
10. **Jernite et al. 2017**: random tree 160 beats FastText-clustered tree 212; learned 148, flat 149. This is counter-evidence. Closeness **2**. — [arXiv 1610.04658](https://arxiv.org/pdf/1610.04658)
11. **Engram 2026**: canonical-ID merging before hashed n-gram embeddings. Removing it is a large regression, numbers in a figure only, no random control. Closeness **2**. — [arXiv 2601.07372](https://arxiv.org/html/2601.07372v1)
12. **TIGER 2023**: random (4×K=255) vs LSH vs RQ-VAE semantic IDs; e.g. Sports R@5 0.007 / 0.0215 / 0.0264. Closeness **2**. — [arXiv 2305.05065](https://arxiv.org/pdf/2305.05065)
13. **Hua et al. 2023, P5 indexing**: RID vs collaborative and semantic indexing; e.g. Beauty HR@5 0.0213 vs 0.0489 (CID). Closeness **1.5**. — [arXiv 2305.06569](https://arxiv.org/pdf/2305.06569)
14. **DSI, Tay et al. 2022**: semantic vs naive vs atomic docids. Semantic wins on NQ10K and NQ320K, not NQ100K. Closeness **1.5**. — [arXiv 2202.06991](https://arxiv.org/pdf/2202.06991v3)
15. **C-BTM, Gururangan et al. 2023**: random document clusters are worse than a dense model. Closeness **1.5**. — [arXiv 2303.14177](https://arxiv.org/pdf/2303.14177)
16. **Collision-free hot tier 2026**: removing random collisions does not help, consistent with a hypothesized regularization effect. Closeness **1.5**. — [arXiv 2601.16531](https://arxiv.org/html/2601.16531v1)
17. **Learning to Collide 2022 / CCE 2023**: learned collisions beat random hashing, by modest margins. Closeness **1**. — [arXiv 2203.15837](https://arxiv.org/pdf/2203.15837); [arXiv 2210.05974](https://arxiv.org/abs/2210.05974v3)
18. **Shi et al. 2018, trivial trees**: a negative control showing that structure, not syntax, drove gains. Closeness **1** (methodological relevance). — [D18-1492](https://aclanthology.org/D18-1492/)

### Inferences
- [I] On novelty, the claim "semantic grouping helps where random grouping with identical parameters does not" is **not new as a general principle**. Our work can claim the specific, controlled demonstration for input-side distributional word classes in transformer LMs, plus the capacity interaction (random ≈ half the gain at d=64, ≈0 at d=128). Positioning should cite TIGER, KD encoding, N-Grammer and the 2026 diffusion paper as precedents, and Jernite 2017 / Mei 2025 as boundary conditions.
- [I] Our control is stronger than most precedents. It keeps exact class sizes via a permutation, uses train-split-only classes, and uses multiple widths. N-Grammer, TIGER and DSI use cardinality-matched but not size-distribution-matched random IDs, and most report no seeds.

### Gaps
- No exact numbers for the 2026 diffusion random control, Singh et al., the Engram ablation or Learning to Collide (figures only or not retrieved).
- Mnih & Hinton and Morin & Bengio primary PDFs were inaccessible because those hosts are blocked in this session.
