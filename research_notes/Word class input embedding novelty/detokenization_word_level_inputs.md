# Detokenization in Transformer LMs and Word-Level / Whole-Word Input Methods (novelty context: causal prefix-word class code)

**Scope**
- Research done 2026-12-13. This is the exhaustive pass, about 45 tool calls.
- "Verified" means I read the arXiv abstract, HTML or PDF text this session.
- Items marked [memory, not re-verified] come from prior knowledge and were not fetched; treat their details as lower confidence.
- aclanthology.org and ar5iv.labs.arxiv.org were blocked by this session's network, so I used arXiv mirrors instead.

**Idea assessed (call it PWC, "prefix-word class")**
- For each BPE token t, take the dictionary word formed by the current word's pieces up to t (the causal prefix word).
- Map it to one of K = 64..512 clusters, and add a learned class vector to the token embedding.
- Toy result: about a 1.24x effective-parameter multiplier. Gains were on multi-piece words and were roughly uniform across frequency in relative terms.

## Q1. Mechanistic evidence for early-layer detokenization: what is it, and how much depth or capacity does it use?

### Takeaway
Six or more independent interpretability lines (2022-2026) agree on the mechanism:
- In layer 1-2, attention moves a token-specific signal from the non-final pieces to the word's last token.
- Early MLPs then compose it with the local embedding into a whole-word ("inner lexicon") representation. The early pieces' identity is then "erased".

The newest and most quantitative study (Busigin & Pinter 2026, 12 models) puts detokenization in the first 6-30% of layers. RoPE models need only 1-5 layers for most words; learned-absolute-PE models need 5-17. Depth grows sublinearly with the number of pieces. The first layer acts as an "extension of the embedding" and cannot be removed. DeepSeek's Engram (2026) provides the most direct capacity evidence: an input-side suffix-n-gram lookup at layer 2 made layer 5 representationally equivalent to baseline layer ~12.

### Cited Findings
**Origin of the concept**
- **Elhage et al. 2022, "Softmax Linear Units" (Anthropic, Transformer Circuits, June 2022)** coined "detokenization". Early-layer neurons map multi-token or compound words to a semantic representation; the cited example is a neuron for "Libertarian" = "Libert"+"arian". This description is second-hand via Kamoda et al. — [Transformer Circuits SoLU](https://transformer-circuits.pub/2022/solu/index.html); [Kamoda et al. 2025](https://arxiv.org/abs/2501.15754)
- SoLU raised the share of neurons with quickly findable interpretations from 35% to 60% — [Anthropic SoLU](https://www.anthropic.com/research/softmax-linear-units)
- [memory, not re-verified] SoLU also describes late-layer "re-tokenization" neurons; no search hit confirmed this.

**Gurnee et al. 2023, "Finding Neurons in a Haystack" (arXiv 2305.01610, May 2023)**
- Sparse probing of 7 models (70M-6.9B) on >100 features found that "early layers make use of sparse combinations of neurons to represent many features in superposition" — [arXiv 2305.01610](https://arxiv.org/abs/2305.01610)
- [memory, not re-verified] The early-layer case studies are n-gram and compound-word features, e.g. multi-token words represented in superposition. The abstract does not name them.

**Kaplan, Oren, Reif, Schwartz, "From Tokens to Words: On the Inner Lexicon of LLMs" (arXiv 2410.05864, Oct 2024; ICLR 2025)**
- The paper finds "intrinsic detokenization": sub-word sequences are combined into word representations at the last token, mainly in early and middle layers. It works for arbitrary splits, typos and OOV words. Its conclusion is that LLMs "maintain a latent vocabulary beyond the tokenizer's scope" — [arXiv 2410.05864](https://arxiv.org/abs/2410.05864)
- Llama2-7B (32 layers):
  - The word/nonword kNN probe reaches ~89% at layer 13. Using the penultimate token gives only ~61%.
  - Patchscopes regenerates multi-token words from layers 5-7 in 64% of cases (peak at layer 7).
  - 77.4% of multi-token words are decoded at some layer, and 22.6% never are.
  - [arXiv 2410.05864 HTML](https://arxiv.org/html/2410.05864v4)
- Attention and FFN:
  - In layers 1-2, the last token attends to its prefix pieces more strongly than single-token words attend to their predecessor.
  - FFN outputs reveal the word a few layers before the residual stream does.
  - Ablating the FFN updates that carry the word cuts retrieval from 85% to 18%.
  - [arXiv 2410.05864 HTML](https://arxiv.org/html/2410.05864v4)
- Feeding a word's last-token hidden state back as a new single input embedding gives 10.5-14.5% fewer tokens at nearly unchanged accuracy (0.519 vs 0.522 on WikiText-103) — [arXiv 2410.05864 HTML](https://arxiv.org/html/2410.05864v4)

**Feucht, Atkinson, Wallace, Bau, "Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs" (arXiv 2406.20086, June 2024; EMNLP 2024)**
- In Llama-2-7b and Llama-3-8B, the last token of multi-token words and entities shows "erasure": information about previous and current tokens is "rapidly forgotten in early layers". The authors use this to read out the implicit vocabulary — [arXiv 2406.20086](https://arxiv.org/abs/2406.20086)
- Previous-token probe accuracy for multi-token entities reportedly falls from ~90% at the embedding layer to near zero by layer 9 of 32. This is a third-party summary, not checked against the paper — [Lacuna summary](https://lacuna.tiptreesystems.com/work/token-erasure-as-a-footprint-of-implicit-vocabulary-items-in-llms/wrk_3bdcc84cea09fec140c2d32060d19675)
- Forward citation, **Feucht, Todd, Wallace, Bau, "The Dual-Route Model of Induction" (arXiv 2504.03022, Apr 2025)**: "concept induction heads" attend to the ends of multi-token words and copy whole lexical units, while token heads copy verbatim. This shows that word-level units are used downstream by in-context mechanisms — [arXiv 2504.03022](https://arxiv.org/abs/2504.03022)

**Lad, Lee, Gurnee, Tegmark, "The Remarkable Robustness of LLMs: Stages of Inference?" (arXiv 2406.19384, June 2024; v3 June 2025)**
- The paper proposes four stages: detokenization, feature engineering, prediction ensembling, residual sharpening. Models keep 72-95% of top-1 accuracy when adjacent layers are deleted or swapped, but "intervening on the first layer is catastrophic … for every model". The authors argue "the first layer is … an extension of the embedding" — [arXiv 2406.19384 HTML](https://arxiv.org/html/2406.19384v3)
- Stage 1 is "the first few layers". Early attention is strongly local. A "subjoiner" head (Pythia-2.8B layer 2, head 5) moves earlier-token information to the final token of multi-token words, and such heads are denser in the first half of the model — [arXiv 2406.19384 HTML](https://arxiv.org/html/2406.19384v3)

**Kamoda et al., "Weight-based Analysis of Detokenization in Language Models" (arXiv 2501.15754, Jan 2025; NAACL Findings 2025)**
- The paper decomposes GPT-2 first-layer attention into position, token and mixed terms. This explains the nearby-token bias and the detokenization attention from the weights alone — [arXiv 2501.15754](https://arxiv.org/abs/2501.15754)

**Busigin & Pinter, "Inside the LLM Word Factory" (arXiv 2606.08562, June 2026; v2 Sept 2026; Findings of EMNLP 2026)**
- Mechanism: two-stage detokenization localized at layer 1 of Llama2-7B. Attention transmits a token-specific signal from the non-final subwords, sometimes via sequential relays, and the MLP "composes it with the local embedding". The structure holds across 12 models from 8 families — [arXiv 2606.08562](https://arxiv.org/abs/2606.08562)
- Depth:
  - Detokenization "concentrates in the first 6-30% of layers across all architectures", and depth is governed by positional encoding, not scale.
  - Layers to reach 80% gap-closed, for k = 2/3/4-piece words:

    | Model | k=2 | k=3 | k=4 |
    |---|---|---|---|
    | Llama2-7B | 2 | 5 | 5 |
    | Gemma-2-2B | 2 | 4 | 5 |
    | Pythia | 3 | 5 | 6 |
    | GPT2-XL (learned PE) | 7 | 14 | 17 |
    | OPT-6.7B (learned PE) | 10 | 13 | 14 |

  - Going from 2 to 3 pieces adds ~3 layers; each further piece adds less than 1.
  - [arXiv 2606.08562 HTML](https://arxiv.org/html/2606.08562v2)
- An early-layer probe predicts detokenization success at 0.94-0.97 AUROC. The paper does not discuss adding word-level input information or the capacity cost — [arXiv 2606.08562 HTML](https://arxiv.org/html/2606.08562v2)

**DeepSeek-AI, "Conditional Memory via Scalable Lookup" / Engram (arXiv 2601.07372, Jan 12 2026)**
- This is the closest thing to a capacity measurement. With a suffix-n-gram lookup added at layer 2:
  - LogitLens KL to the final output drops in early blocks.
  - CKA shows "Engram-27B layer 5 aligns most closely with MoE layer ~12".
  - The authors call this "functionally equivalent to added effective depth", because early layers no longer reconstruct static patterns.
  - [arXiv 2601.07372 HTML](https://arxiv.org/html/2601.07372v1)
- Removing Engram at inference keeps only 29-44% of factual-recall performance (TriviaQA 29%) but 81-93% of reading comprehension — [arXiv 2601.07372 HTML](https://arxiv.org/html/2601.07372v1)

**SAE and other mech-interp evidence**
- Dooms & Wilhelm, "Tokenized SAEs" (arXiv 2502.17332, Feb 2025): unigram (token-identity) features dominate SAE features in early layers and bigram features in later ones. Adding a per-token lookup bias to the SAE frees capacity for semantic features. This is an SAE-level analogue of "give the model a lookup so it need not reconstruct it" — [arXiv 2502.17332](https://arxiv.org/html/2502.17332v1)
- [memory, not re-verified] Nanda et al., "Fact Finding" (Alignment Forum, Dec 2023): in Pythia-2.8B, early MLPs (~layers 2-6) act as a lookup on multi-token athlete names — [Alignment Forum](https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB/fact-finding-attempting-to-reverse-engineer-factual-recall)
- Chai et al., "Tokenization Falling Short" (arXiv 2406.11687; EMNLP Findings 2024): LLMs stay sensitive to character-level perturbations that change segmentation. Scale mitigates but does not remove this, and BPE-dropout helps — [arXiv 2406.11687](https://arxiv.org/abs/2406.11687)

### Inferences
- **Depth budget.** In modern RoPE LMs, word assembly takes about 2 layers for 2-piece words and about 5 for 3-4-piece words, i.e. roughly 6-15% of a 32-layer model. Refinement continues into the middle layers (the probe peaks at layer 13 of 32). In small toy models with few layers, the same work would be a larger fraction of depth. This could explain why a toy setting shows a noticeable effective-parameter gain (1.24x) from pre-supplying word information, and it suggests the gain may shrink with depth and scale. That prediction is untested.
- **Ceiling.** Engram's ~7-layer shift is an upper-bound-like reference for a much richer lookup (millions of rows, n-grams across words). It is not a prediction for a K = 64-512 class code.
- **Information content.** A class code carries at most 6-9 bits, while the inner lexicon recovers exact word identity. So PWC probably acts as a coarse syntactic/semantic prior plus a "this is a word-so-far" signal rather than a replacement for detokenization. That fits uniform relative gains across frequency rather than gains concentrated on rare words.
- **Mechanistic fit.** The detokenization mechanism is "layer-1 attention gathers prefix pieces, then the MLP looks up the word". PWC pre-computes a compressed version of exactly what the layer-1 attention-plus-MLP pair produces, so it is well motivated mechanistically.

### Gaps
- No paper directly measures detokenization cost as a fraction of parameters or FLOPs in a standard LM. Estimates are layer-index based.
- Exact layer numbers in Feucht et al. and the compound-word case studies in Gurnee et al. were not checked against the full text.
- The "fast and slow word-level" paper named in the brief could not be identified.

## Q2. Word-level, hierarchical and token-free architectures, and superword tokenizers

### Takeaway
Hierarchical and byte models (Hourglass, dynamic pooling, MegaByte, SpaceByte, BLT, HAT, AU-Net, H-Net) change the unit of backbone computation, often pooling at word boundaries. By 2025-2026 they roughly tie or beat BPE at matched compute (H-Net, AU-Net, HAT). None adds a prefix-word identity to each subword. In BLT, the component that is truly analogous to PWC (hash n-gram embeddings added to each byte) yields large gains: 0.850 → 0.826 BPB.

### Cited Findings
**Word- and patch-pooling models**
- **HAT** (Neitemeier et al., arXiv 2501.10322, Jan 2025; ICLR 2025, Aleph Alpha) uses a character encoder that produces word embeddings, a word-level backbone, and a character decoder. Up to 7B parameters, it matches subword baselines downstream and is markedly more robust to perturbations — [arXiv 2501.10322](https://arxiv.org/abs/2501.10322v1)
- **AU-Net** (Videau et al., "From Bytes to Ideas", arXiv 2506.14761, June 2025; NeurIPS 2025) pools bytes at word boundaries, then at 2-word and 4-word levels. At 1B-equivalent size on 370B tokens, AU-Net-4 vs the BPE baseline scores 73.7 vs 70.2 on HellaSwag, 31.7 vs 27.0 on MMLU, and 5.3 vs 4.4 on GSM8K. Shallow hierarchies tie BPE at controlled compute — [arXiv 2506.14761](https://arxiv.org/abs/2506.14761)
- **H-Net** (Hwang, Wang, Gu, "Dynamic Chunking", arXiv 2507.07955, July 2025; ICLR 2026) learns its chunking (~4.5-5 bytes/chunk). A one-stage byte-level H-Net matches a BPE Transformer at >1B parameters with matched FLOPs-per-byte and data — [arXiv 2507.07955](https://arxiv.org/abs/2507.07955)
- **Word-pooled tokenization** (Thawani et al., arXiv 2310.11628, EMNLP Findings 2023) pools characters or bytes within words into word representations for the main LM — [arXiv 2310.11628](https://arxiv.org/html/2310.11628.pdf)
- **Lee 2022** (arXiv 2211.12677) builds byte-derived word embeddings and adds them "by residual connection" to the other input embeddings, in an encoder setting — [arXiv 2211.12677](https://arxiv.org/pdf/2211.12677)
- [memory, not re-verified] **Hourglass** (Nawrot et al., arXiv 2110.13711) and **Dynamic Token Pooling** (Nawrot et al., arXiv 2211.09761). The latter reports that whitespace/word-boundary pooling beats fixed pooling — [arXiv 2110.13711](https://arxiv.org/abs/2110.13711)
- [memory, not re-verified] **MANTa** (Godey et al., arXiv 2212.07284, EMNLP Findings 2022) learns end-to-end differentiable segmentation — [arXiv 2212.07284](https://arxiv.org/abs/2212.07284)
- [memory, not re-verified] **MegaByte** (arXiv 2305.07185) uses fixed byte patches. **SpaceByte** (arXiv 2404.14408) places global blocks at space-like (word) boundaries and is competitive with subword models at fixed compute — [arXiv 2404.14408](https://arxiv.org/abs/2404.14408)
- [memory, not re-verified] **T-FREE** (Deiseroth et al., arXiv 2406.19223) represents words as sums of hashed character-trigram embeddings.

**BLT and the hash n-gram ablation**
- **BLT** (Pagnoni et al., arXiv 2412.09871, Dec 2024; ACL 2025) uses entropy-based patches. The local encoder adds hashed byte-n-gram embeddings (n = 3..8, causal suffixes) to each byte embedding — [arXiv 2412.09871](https://arxiv.org/pdf/2412.09871)
- Ablation, 1B model on 100B bytes:
  - Training-distribution BPB is 0.850 without n-gram embeddings and 0.826 with n = 3-8 at 400k rows per n (Wikipedia 0.892 → 0.831).
  - The rows-per-n is the most important hyperparameter, with diminishing returns after ~300K hashes.
  - With n-grams, a 1-layer encoder (0.822) beats a 5-layer one (0.844), i.e. the lookup substitutes for encoder depth.
  - [arXiv 2412.09871 HTML](https://arxiv.org/html/2412.09871v1)

**Superword and other tokenizers**
- **SuperBPE** (Liu et al., arXiv 2503.13423, Mar 2025; COLM 2025) learns subwords first, then lifts whitespace pretokenization to learn superwords. At 8B with the same size, vocabulary and compute, it scores +4.0% absolute average over 30 tasks (+8.2 MMLU), wins 25/30, needs 27% less inference compute, and uses up to 33% fewer tokens — [arXiv 2503.13423](https://arxiv.org/abs/2503.13423)
- **BoundlessBPE** (Kensho, arXiv 2504.00178, Mar 2025) merges adjacent single-token pretokens into superwords. v1 claims up to 15% more bytes/token, and the Rényi-efficiency claims differ between v1 and v2. "Faster Superword Tokenization" (arXiv 2604.05192, Apr 2026) shows near-equivalence with SuperBPE. No downstream LM results were found — [arXiv 2504.00178](https://arxiv.org/abs/2504.00178); [arXiv 2604.05192](https://arxiv.org/pdf/2604.05192)
- **Length-MAX** (Dong & Su, arXiv 2511.20849, Nov 2025) has 14-18% fewer tokens/char than BPE. GPT-2 at 124M/355M/1.3B needs 18.5/17.2/18.5% fewer steps to reach a fixed validation loss, with LAMBADA perplexity −11.7% and HellaSwag +4.3% — [arXiv 2511.20849](https://arxiv.org/abs/2511.20849v1)
- **SupraTok** (TACL 2026) is a whitespace-crossing tokenizer with matched-compute downstream tests at a 256k vocabulary. Search snippet only; details unverified — [TACL 2026.tacl-1.80](https://aclanthology.org/2026.tacl-1.80.pdf)
- **Multi-word tokens (MWT)** (Gee et al., arXiv 2402.09949, 2024) adds frequent multi-word expressions to the vocabulary, initialized by fast vocabulary transfer, for sequence compression — [arXiv 2402.09949](https://arxiv.org/html/2402.09949v2)

### Inferences
- Word-boundary pooling now ties or beats BPE at matched compute (AU-Net, H-Net, HAT). So explicit word structure is useful, but these methods restructure the model, and PWC is a drop-in input feature.
- A causal LM that pools words must delay word information until the word is complete. HAT and AU-Net feed the backbone only at word boundaries. PWC's "word-so-far" view, available at every piece, is structurally different.
- BLT's ablation is the cleanest evidence that cheap causal local-identity lookups added at the input substitute for encoder depth.

### Gaps
- No controlled comparison was found of "subword LM + word-level side feature" against a "hierarchical word-pooled LM" at equal compute.
- SpaceByte, Hourglass and MegaByte numbers were not re-verified.

## Q3. Methods that add explicit whole-word, prefix-word, word-class or n-gram identity to each subword token (prior art and closeness)

### Takeaway
Prior art is dense around PWC's ingredients but no exact match was found:
- **Causal suffix lookups added at the input:** over-encoding, Engram and its 2026 follow-ups, SCONE, BLT, LongCat N-gram embedding.
- **Cluster/class codes as lookup keys:** N-Grammer's latent cluster IDs, factored LMs with automatic word classes.
- **Whole-word features copied to every subword:** Sennrich & Haddow; Syntax-Infused Transformer.
- **Causal longest-match lookup of a word-level dictionary at every subword:** MoWE.

The closest single match is MoWE (2023/2024). At each subword it takes the longest left-context dictionary match (a 1M-entry word-level vocabulary) and maps it many-to-one onto 32K experts. Functionally, that is a causal prefix-word lookup followed by a hash-cluster code, but it is injected as an FFN expert in middle layers of T5 rather than as an added input embedding with learned or semantic clusters.

### Cited Findings
**A. Causal n-gram / suffix lookups added at the input or early residual**
- **Over-Tokenized Transformer / over-encoding** (Huang et al., arXiv 2501.16975, Jan 2025; ICML 2025)
  - Mechanism: input embedding = sum of 1-, 2-, …, n-gram embeddings of x_i and its predecessors, hashed mod m (default n = 3, m = 12.8M, low-rank slices).
  - Results:
    - 400M + OE-12.8M ≈ 1B baseline (OLMo2). The 400M appears to count dense parameters only: OE adds ~13B embedding parameters on OLMoE-1.3B.
    - Loss is log-linear in m: L = 2.6754 − 0.0256·log10(m).
    - Loss gain is −0.082 at OLMoE-1.3B and −0.076 at 7B.
  - No per-token or frequency analysis.
  - [arXiv 2501.16975 HTML](https://arxiv.org/html/2501.16975v2); [PMLR v267](https://proceedings.mlr.press/v267/huang25bb.html)
- **Engram** (DeepSeek, arXiv 2601.07372, Jan 2026)
  - Mechanism:
    - The key is the suffix 2-3-gram of compressed token ids: NFKC and lowercasing collapse "Apple" and " apple", shrinking a 128k vocabulary by 23%.
    - Lookup uses multi-head hashing.
    - The result passes through a hidden-state-conditioned sigmoid gate and a short causal conv, and is added to the residual at layers 2 (best single location) and 15.
  - Results:
    - Iso-parameter, iso-FLOP vs MoE-27B: validation loss 1.634 → 1.622, MMLU 57.4 → 60.4, BBH +5.0.
    - The allocation law is U-shaped, with the best split around 75-80% MoE / 20-25% Engram.
  - [arXiv 2601.07372 HTML](https://arxiv.org/html/2601.07372v1)
- **Engram follow-ups (2026)**
  - Collision-free hot-tier for frequent n-grams gives no gain at iso-parameters — [arXiv 2601.16531](https://arxiv.org/html/2601.16531v1)
  - Tensorized Engram (CP-factorized n-grams sharing latents across orders) matches or beats Engram with fewer parameters — [arXiv 2606.08347](https://arxiv.org/abs/2606.08347)
  - Tokenizer-Agnostic Engram uses polynomial hashing so byte-equivalent token sequences hash equally, with comparable performance; an N=1 ablation shows little gain — [arXiv 2607.29065](https://arxiv.org/abs/2607.29065)
  - X-GRAM uses frequency-aware dedicated capacity for head tokens plus hashed tail, injected into attention values and residuals; up to +4.4 points average at 0.73-1.15B — [arXiv 2604.21724](https://arxiv.org/abs/2604.21724)
  - Lngram learns discrete keys from hidden states and does exact table lookup; it claims to beat Engram, with no numbers in the abstract — [arXiv 2605.24869](https://arxiv.org/abs/2605.24869)
- **LongCat "Scaling Embeddings Outperforms Scaling Experts"** (Meituan, arXiv 2601.21204, Jan 2026)
  - N-gram embedding scaling has a better Pareto frontier than adding experts at high sparsity, but excessive allocation underperforms MoE.
  - LongCat-Flash-Lite has 68.5B total parameters, with 31.4B (46%) in N-gram embeddings.
  - [arXiv 2601.21204](https://arxiv.org/abs/2601.21204)
- **SCONE** (Yu, Cohen et al., Google, arXiv 2502.01637, Feb 2025) gives contextualized embeddings for frequent n-grams ("f-grams") from a jointly trained f-gram model, cached and offloaded. It beats a 1.9B baseline at half the inference FLOPs — [arXiv 2502.01637](https://arxiv.org/abs/2502.01637v1)
- **BLT hash n-grams** (see Q2) reduce BPB from 0.850 to 0.826 — [arXiv 2412.09871 HTML](https://arxiv.org/html/2412.09871v1)

**B. Cluster/class codes as input keys**
- **N-Grammer** (Roy, Anil et al., Google, arXiv 2207.06366, July 2022)
  - Mechanism:
    - Token embeddings are clustered by per-head product quantization with mini-batch k-means into k ≈ 4K-8K latent cluster IDs.
    - The latent bigram id is z_i + k·z_{i−1}, hashed into a 196K-393K bigram vocabulary.
    - The bigram embedding and unigram embedding are each layer-normed and concatenated.
    - Placing the layer at the beginning of the network works best.
  - Results on C4:
    - Best N-Grammer reaches 14.79 perplexity (343M parameters) vs Transformer 15.32 (234M) and Transformer-L 14.70 (284M, 20 layers), with higher throughput (356.9 vs 331.1 ex/s).
    - It reaches Primer's 1M-step perplexity in 465K steps.
    - Clusters are semantically themed (e.g. "animals and fruits", "arts").
  - [arXiv 2207.06366 PDF](https://arxiv.org/pdf/2207.06366)
- **Factored RNN LMs**
  - Wu et al. (IWSLT 2012; COLING 2012) feed word factors (stem, lemma, POS, morphological class) at the input — [IWSLT 2012 Wu](https://aclanthology.org/www.mt-archive.info/IWSLT-2012-Wu.pdf)
  - Niehues et al. (KIT) use surface form, POS and *automatic word class* as input factors — [KIT](https://isl.iar.kit.edu/english/4445.php)
  - Adel et al. (ACL 2013) add a POS feature vector to the RNNLM input layer — [ACL 2013 Adel](https://aclanthology.org/www.mt-archive.info/10/ACL-2013-Adel.pdf)
  - [memory, not re-verified] Bilmes & Kirchhoff 2003 (factored LMs) and Alexandrescu & Kirchhoff 2006 (factored neural LMs, NAACL N06-2001) — [N06-2001](https://aclanthology.org/N06-2001.pdf)

**C. Whole-word features or boundaries copied to each subword**
- **Sennrich & Haddow, "Linguistic Input Features Improve NMT"** (WMT 2016, arXiv 1606.02892)
  - Factored encoder embeddings (lemma, subword tags, morphology, POS, dependency label) are concatenated. "To annotate the segmented source text with features, we copy the word's feature value to all its subword units."
  - Subword tags mark B/I/E of a word, or O for a full word.
  - Perplexity, BLEU and chrF3 improve on EN↔DE.
  - [arXiv 1606.02892 PDF](https://arxiv.org/pdf/1606.02892v2)
- **Syntax-Infused Transformer** (Sundararaman et al., arXiv 1911.06156, 2019)
  - Each subword gets its parent word's POS tag (plus case and subword-position tags). The embeddings are concatenated to the subword embeddings.
  - Results: +0.7 BLEU on WMT14 EN-DE (up to +1.99 on low-data fractions). POS embeddings were also added to BERT for GLUE, where gains differ by version.
  - [arXiv 1911.06156](https://arxiv.org/pdf/1911.06156)
  - A 2026 variant adds tag embeddings only at the first subword, to avoid over-weighting multi-piece words — [arXiv 2608.06111](https://arxiv.org/pdf/2608.06111)
- **Gow-Smith et al., "Word Boundary Information Isn't Useful for Encoder Language Models"** (arXiv 2401.07923, Jan 2024; RepL4NLP)
  - The paper pretrained 29 encoders at 4 scales with alternative word-boundary signals; per a search snippet these include learned binary, word-index and subword-index (intra-word position) embeddings added to the input.
  - It finds "no substantial improvements" on GLUE, NER, Superbizarre or FLOTA.
  - This is the main negative result for boundary/intra-word-position embeddings, in encoders only.
  - [arXiv 2401.07923](https://arxiv.org/abs/2401.07923); [PDF](https://arxiv.org/pdf/2401.07923)
- **BabyLM morphology** ("Mask and You Shall Receive", arXiv 2510.20475, 2025) projects a morphological encoding and adds it to the standard token embedding, in an MLM setting — [arXiv 2510.20475](https://arxiv.org/pdf/2510.20475)

**D. Dictionary / word-keyed lookups during processing**
- **MoWE, "Memory Augmented Language Models through Mixture of Word Experts"** (dos Santos et al., arXiv 2311.10768, Nov 2023; NAACL 2024)
  - Routing vocabulary: Wikidata entity and relation names, lowercased and whitespace-split, top 1M by C4 frequency, plus the 32K T5 vocabulary.
  - Routing: "for each default token t_i, it checks the subsequences ending at t_i (up to 8 tokens back) and takes the routing id of the longest match." This uses left context only, so it is compatible with decoding.
  - Ids are mapped to 32K experts (shared across ids). MoWE layers sit at blocks 5 and 10 (Base) in both encoder and decoder.
  - Results:
    - MoWE-Base scores 39.4 TriviaQA EM vs 36.0 for T5.1.1-XL, at ~4.3x faster training.
    - Disabling experts for high-ID words drops EM from 35.1 to 25.6.
    - Routing-vocabulary size helps up to 1M.
  - [arXiv 2311.10768 HTML](https://arxiv.org/html/2311.10768v1)
- **Kaplan et al. 2024** use a multi-token word's last hidden state as a new input embedding (see Q1) — [arXiv 2410.05864](https://arxiv.org/abs/2410.05864)
- **Feng et al.**, "Memory Augmented Lookup Dictionary based LM for ASR" (arXiv 2301.00066, Dec 2022): the abstract claims gains on WER/CER and tail tokens but does not describe the keying — [arXiv 2301.00066](https://arxiv.org/abs/2301.00066)
- **Gemma 3n Per-Layer Embeddings (2025)** add token-id-keyed embeddings at every layer, keyed on the token, not the word — [Gemma 3n docs](https://ai.google.dev/gemma/docs/3n)
- **CoPE** (Golovneva et al., arXiv 2405.18719, May 2024) uses gated contextual positions that can count words or sentences. It is word-aware position, not word identity, and improves perplexity in small models — [arXiv 2405.18719](https://arxiv.org/abs/2405.18719v2)

**E. Low relevance (listed because the brief named them)**
- **Zipfian Whitening** (Yokoi et al., arXiv 2411.00680, NeurIPS 2024) does frequency-weighted PCA whitening of word-embedding spaces for STS. It does not inject word identity — [arXiv 2411.00680](https://arxiv.org/abs/2411.00680)
- [memory, not re-verified] **CharacterBERT** (El Boukkouri et al., arXiv 2010.10392, COLING 2020) replaces wordpieces with a char-CNN word embedding. BERT whole-word masking is a training objective, not an input feature.

### Closeness table (5 = nearly identical to PWC, 1 = tangential)

| # | Method (year) | What is keyed, and how injected | Causal prefix? | Class/cluster code? | Closeness |
|---|---|---|---|---|---|
| 1 | MoWE (2023/24) | Longest left-context match into a 1M word dictionary → many-to-one onto 32K experts (FFN in mid layers) | Yes (left-context longest match at every token) | Hash-shared experts (≈ coarse code) | **4.5** |
| 2 | N-Grammer (2022) | k-means/PQ cluster IDs of tokens → bigram of cluster IDs → hashed embedding concatenated at the first layer | Yes (current + previous token) | Yes (4K-8K learned clusters) | **4** |
| 3 | Over-encoding (2025) | Hashed 1-3-gram token embeddings summed into the input | Yes | No (hashed, ~12.8M rows) | **4** |
| 4 | Engram + follow-ups (2026) | Hashed suffix 2-3-grams of normalized tokens, gated, added at layer 2 | Yes | No (hashed; Lngram uses learned discrete keys) | **4** |
| 5 | Sennrich & Haddow (2016) / Syntax-Infused (2019) | Whole-word lemma/POS copied to every subword + B/I/E/O tags; concatenated embeddings | No (whole word, bidirectional encoder) | POS = ~50-class code | **3.5** |
| 6 | BLT hash n-grams (2024) | Hashed byte n-grams (3-8) added to byte embeddings | Yes | No | 3.5 |
| 7 | SCONE (2025) | Contextual embeddings of frequent n-grams, cached | Yes | No | 3.5 |
| 8 | LongCat N-gram embedding (2026) | N-gram embeddings at scale, compared against MoE | Yes | No | 3 |
| 9 | X-GRAM (2026) | Frequency-aware token-indexed lookups, injected into values and residuals | Yes | Partly (head/tail split) | 3 |
| 10 | Lngram (2026) | N-grams over learned discrete latent symbols | Yes | Yes (learned) | 3 (details unverified) |
| 11 | Factored RNNLM with automatic word classes (2012-13) | Word-class/POS factors at the input of word-level LMs | Word-level (whole word = token) | Yes | 3 |
| 12 | Gow-Smith et al. (2024) | Word-boundary / intra-word-position embeddings added to input (negative result) | Encoder | No | 2.5 |
| 13 | Lee (2022) | Byte-built word embedding added residually to the input | Encoder | No | 2.5 |
| 14 | Kaplan et al. (2024) | Last-token hidden state used as a new word embedding | Yes (post hoc) | No | 2.5 |
| 15 | HAT (2025) | Character encoder → word embeddings → word backbone | Only completed words | No | 2 |
| 16 | AU-Net (2025) | Word / 2-word / 4-word byte pooling | Only completed words | No | 2 |
| 17 | H-Net (2025) | Learned dynamic chunks | Chunk-level | No | 1.5 |
| 18 | Word-pooled tokenization (2023) | Pooling within words | Completed words | No | 2 |
| 19 | SpaceByte / MegaByte / Hourglass / Dynamic pooling | Patch or word-boundary global blocks | Patch-level | No | 1.5 |
| 20 | SuperBPE / BoundlessBPE / MWT / Length-MAX / SupraTok | Vocabulary change (superwords) | n/a | No | 1.5 |
| 21 | CoPE (2024) | Word-counting contextual positions | Yes | No | 1.5 |
| 22 | Gemma 3n PLE (2025) | Per-layer token-id embeddings | Token only | No | 1.5 |
| 23 | Tokenized SAEs (2025) | Per-token lookup bias in an SAE (analysis tool) | n/a | No | 1 |
| 24 | BabyLM morphology add (2025) | Morphological encoding added to token embedding | MLM | No | 2 |
| 25 | Zipfian whitening (2024) | Embedding-space post-processing | n/a | No | 1 |
| 26 | CharacterBERT (2020) | Char-CNN word embedding replaces wordpieces | Encoder | No | 1.5 |

### Closest 5 matches (explicit)
1. **MoWE** (arXiv 2311.10768) does what PWC's lookup does: a left-context longest match against a word-level dictionary at every subword token, with a many-to-one map to a smaller code space. It differs in where and how the result enters the model: an FFN expert in middle layers of an encoder-decoder T5, focused on knowledge, with hash-like sharing rather than semantic clusters.
2. **N-Grammer** (arXiv 2207.06366) is the closest "cluster code at the input" precedent: learned k-means cluster IDs (thousands), combined over a bigram and injected at the first layer. It differs in being token-level (not word-aligned), using bigrams across word boundaries, and concatenating rather than adding.
3. **Over-encoding** (arXiv 2501.16975) has the same injection point (summed into the input embedding) and uses causal previous-token n-grams. A 3-gram key contains the prefix word for words of up to 3 pieces. It differs in using huge hashed tables, no word alignment, and no clustering.
4. **Engram** and its 2026 follow-ups (arXiv 2601.07372 etc.) use causal suffix n-grams with tokenizer normalization, added to the early residual (layer 2) with gating. They provide mechanistic evidence that early layers are freed. They differ in the same ways as over-encoding.
5. **Sennrich & Haddow 2016 / Syntax-Infused Transformer 2019** (arXiv 1606.02892, 1911.06156) attach a *class of the whole word* (POS, ~50 classes; lemma) and B/I/E/O position to every subword. They differ in being non-causal (full word, encoder), using a supervised tagger, and concatenating.

### Inferences
- **Novelty.** No paper found combines (i) a word-boundary-reset causal prefix word as the key, (ii) compression to a small (K ≤ 512) class codebook, and (iii) addition to the input token embedding in a causal subword LM. The nearest neighbors cover each element separately: MoWE for (i), N-Grammer and factored LMs for (ii), over-encoding and Engram for (iii). A fair framing: "a word-aligned, ultra-low-capacity, cluster-coded member of the input n-gram-embedding family (over-encoding, Engram, N-Grammer), motivated by detokenization." Reviewers will likely ask for comparisons against:
  - (a) over-encoding / Engram at matched added parameters;
  - (b) an exact (unclustered) prefix-word embedding table;
  - (c) N-Grammer-style learned clusters;
  - (d) B/I/E/O or intra-word-position embeddings alone, to separate "boundary signal" from "identity signal". Gow-Smith et al. found boundary signals alone unhelpful in encoders.
- **Parameter efficiency is PWC's distinctive claim.** Over-encoding's "400M ≈ 1B" uses roughly 10^9-10^10 extra sparse embedding parameters. N-Grammer adds ~100M. PWC adds K·d (≤ 512·d), which is negligible. If the 1.24x multiplier survives at scale, the per-added-parameter efficiency would be far higher than any of these. That is inferred and must be verified.
- **Frequency profile as a differentiator.**
  - Chung & Kim (2025) show that larger vocabularies cut loss almost entirely on the ~2,500 most frequent words, and that rare-tail loss rises (see Q4).
  - Engram's gains are knowledge-heavy.
  - PWC's roughly uniform relative gains across frequency therefore look like a different mechanism: a class prior rather than memorization.
  - This is a potentially publishable contrast, but none of the cited papers reports a frequency-stratified analysis of n-gram input embeddings, so it is untested against them.

### Gaps
- No work using word-boundary-reset (within-word prefix) keys for input n-gram embeddings was found, despite targeted searches ("word-level n-gram memory", "word-aware subword embeddings", "dictionary-augmented LM", "intra-word position"). This absence is evidence, not proof.
- MoWE's exact id-to-expert mapping (hash vs learned) and Lngram's codebook details were not extracted.
- Per-feature BLEU gains for Sennrich & Haddow were not extracted.

## Q4. How much loss or accuracy improvement comes from better tokenization or larger (input) vocabularies at fixed compute?

### Takeaway
Gains at fixed compute are substantial and consistent:
- SuperBPE: +4.0% average downstream, +8.2 MMLU at 8B.
- Length-MAX: ~18% fewer steps to a fixed loss at 124M-1.3B.
- Over-encoding: log-linear loss gains in input vocabulary; 400M + OE ≈ 1B.
- Engram: −0.012 validation loss and +3 MMLU iso-parameter.
- Word-pooled byte models now match BPE.

Mechanistically, Chung & Kim (NeurIPS 2025) find that larger vocabularies help almost entirely on the top ~2,500 frequent words, which contrasts with PWC's uniform-across-frequency profile.

### Cited Findings
- **SuperBPE** (8B, fixed size, vocabulary and compute): +4.0% average over 30 tasks, +8.2 MMLU, 27% less inference compute — [arXiv 2503.13423](https://arxiv.org/abs/2503.13423)
- **Length-MAX:** 18.5/17.2/18.5% fewer steps to a fixed validation loss at 124M/355M/1.3B, 18% less embedding and KV memory — [arXiv 2511.20849](https://arxiv.org/abs/2511.20849v1)
- **Over-encoding:** L = 2.6754 − 0.0256·log10(m) on OLMoE-1.3B; −0.082 / −0.076 loss at 1.3B / 7B; a larger output vocabulary can hurt small models — [arXiv 2501.16975 HTML](https://arxiv.org/html/2501.16975v2)
- **Engram-27B vs MoE-27B:** validation loss 1.634 → 1.622, Pile 1.960 → 1.950, MMLU +3.0, BBH +5.0 — [arXiv 2601.07372 HTML](https://arxiv.org/html/2601.07372v1)
- **LongCat:** N-gram embedding beats adding experts at high sparsity, but over-allocation hurts — [arXiv 2601.21204](https://arxiv.org/abs/2601.21204)
- **SCONE:** beats a 1.9B baseline at half the inference FLOPs — [arXiv 2502.01637](https://arxiv.org/abs/2502.01637v1)
- **Chung & Kim, "Exploiting Vocabulary Frequency Imbalance in LM Pre-training"** (arXiv 2508.15390, Aug 2025; NeurIPS 2025)
  - Scaling the vocabulary from 24K to 196K at fixed data and compute: above 24K "every common word is already tokenized as a single token".
  - Larger vocabularies cut cross-entropy almost entirely on the 2,500 most frequent words, while rare-tail loss rises.
  - These frequent words are ~75% of benchmark tokens.
  - Scaling parameters gives the same frequent-word benefit.
  - [arXiv 2508.15390](https://arxiv.org/abs/2508.15390)
- **Limisiewicz et al., "Compute Optimal Tokenization"** (arXiv 2605.01188, May 2026; TMLR 2026): 988 models from 50M to 7B. Parameters should scale with bytes; the optimal compression rate differs from BPE's 4.57 bytes/token and falls as compute grows — [arXiv 2605.01188](https://arxiv.org/abs/2605.01188)
- **Gigant, Peng, Quesnelle** (arXiv 2604.27263, Apr 2026): in a byte-level simulation, the critical benefits of subword tokenization are throughput and subword-boundary priors — [arXiv 2604.27263](https://arxiv.org/abs/2604.27263)
- **AU-Net 1B-equivalent vs BPE:** MMLU 31.7 vs 27.0, HellaSwag 73.7 vs 70.2 — [arXiv 2506.14761](https://arxiv.org/abs/2506.14761). **H-Net** matches BPE at >1B under matched compute — [arXiv 2507.07955](https://arxiv.org/abs/2507.07955)
- [memory, not re-verified] **Tao et al. 2024, "Scaling Laws with Vocabulary"** (arXiv 2407.13623, NeurIPS 2024): the compute-optimal vocabulary grows with model size, and most LLMs under-size it (e.g. ~216K suggested for Llama-2-70B vs 32K used) — [arXiv 2407.13623](https://arxiv.org/abs/2407.13623)

### Inferences
- **Benchmark baseline.** Cheap input-side lexical lookups are now an established way to gain loss at fixed FLOPs. PWC should be benchmarked against them at matched added parameters, and against vanilla baselines at matched FLOPs.
- **Mechanism contrast.** Gigant et al. single out "subword boundary priors" as a key benefit of tokenization. That gives independent support for PWC's word-boundary-aligned keying adding something beyond fixed-order n-grams. This is inferred, not tested.
- **Frequency contrast.** Chung & Kim's frequent-word concentration versus PWC's frequency-uniform relative gains is the sharpest available contrast for a novelty argument.

### Gaps
- No source quantifies how much tokenization gain comes from multi-piece words specifically.
- Exact optimal compression-rate values (2605.01188) and the factor breakdown in 2604.27263 were not retrieved.
- No independent replication of SuperBPE's MMLU gain was found.
