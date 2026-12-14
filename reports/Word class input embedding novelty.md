# A causal twist revives twenty-year-old factor embeddings

Adding a word-class embedding to a language model's input is not new. Factored neural LMs did it in 2006. Brown clusters were used as LM factors by 2013–2015. SenseBERT summed class embeddings into BERT's input in 2019. LIME (Dec 2025) adds POS and NER tag embeddings to the token embeddings of 0.5–2B decoder LMs. What no paper we found does is the combination at the centre of your idea. That combination has three parts: an unsupervised whole-word class with small K (64–512); a key that is the **causal prefix word spelled so far**, so the label never sees the rest of the word; and a measurement of the benefit as a **scale-invariant effective-parameter multiplier**. The causal key is the most defensible methodological novelty, and the literature gives it a sharp edge. LIME copies each word's tag to every subword and tags with a bidirectional tagger. Under strictly causal evaluation its accuracy gain collapses from about +1.0 pp to **+0.05 pp at 1B and 2B**, so most of the best-known recent result may be leakage your design avoids by construction. The rest of the idea is known or neighbouring:
- Input-side lookup tables are a crowded 2025–2026 field (Over-Encoding, Engram, FactorEngram, COUNT, the speedrun bigram hash).
- "A small tweak gives a constant multiplier with an unchanged exponent" is the expected pattern (Hestness 2017; SwiGLU ≈1.17× and RoPE ≈1.44× at 3.6M parameters).
- "Input injection helps, an output-side auxiliary doesn't" is documented in four separate literatures.

The real contribution would be a decomposition. It should show whether semantic sharing adds anything on top of exact n-gram identity, which is now the field's central open question. The biggest risk is that the toy setting inflates the gain. A 512-piece BPE makes almost every word multi-token, and a 2-layer model has no spare depth for detokenization. Both conditions disappear in a 12-layer, 50k-vocabulary model.

## Each component has a precedent; only the combination is unclaimed

The idea, written out, is

$$e_t = E[x_t] + C\big[\kappa(\pi_t)\big],\qquad \pi_t = \text{word spelled by the pieces } x_{s(t)},\dots,x_t,$$

where s(t) is the start of the current word and κ maps words to K classes. Two regimes need to be kept apart, because the literature splits along the same line.

For a single-token word, π_t is a function of x_t alone. The class term is then a pure reparameterization: E′[x] = E[x] + C[κ(x)] spans exactly the same functions. What changes is the optimization geometry. Under SGD the effective update of E′_x is

$$\Delta E'_x = -\eta\Big(g_x + \sum_{y:\,\kappa(y)=\kappa(x)} g_y\Big),$$

which is a fixed preconditioner (I + BBᵀ), where B is the V×K class-membership matrix. This is the "shared gradient" mechanism that SenseBERT, Leviathan and the rare-word literature appeal to.

For a continuation piece, π_t depends on earlier tokens. The class term then carries real new information at layer 0: a compressed (log₂K = 6–9 bit) summary of a within-word n-gram. That puts it in the family of N-Grammer, Over-Encoding and Engram. The component-by-component picture follows.

| Component | Closest prior (year) | Closeness | What remains new |
|---|---|---|---|
| Class/feature added to input embedding | Factored NLM (2006); SenseBERT (2019); LIME (2025) | High | Unsupervised whole-word clusters in causal transformer pretraining with BPE |
| n-gram / hash / memory input tables | N-Grammer (2022); Over-Encoding (2025); Engram (2026); FactorEngram, COUNT (2026) | Medium | Word-aligned, semantically clustered key at ~K·d parameters |
| Causal prefix-word lookup | MoWE (2023/24) | Medium-high | Using it as an additive input code with semantic classes |
| Scaling characterization | Hestness (2017); N_eff laws (Frantar, Kumar, Krajewski) | Pattern known | The specific measurement, if it survives scale |
| Auxiliary class objective | CLIMB (2023); Entities as Experts (2020); Over-Tokenized (2025) | High | Only the exact 2×2 for word classes in decoder LMs |
| Rare-word handling | FRAGE (2018); AGG (2022); Leviathan (2026) | Low-medium | A frequency-uniform rather than tail-concentrated gain profile |

### Class and feature input embeddings: established since 2006, never with causal unsupervised clusters

Alexandrescu & Kirchhoff's factored neural LMs mapped words plus factors (POS, affixes, morphological tags) into a continuous space. They "significantly reduce[d] perplexity on sparse-data tasks" in Arabic and Turkish ([ACL N06-2001](https://aclanthology.org/N06-2001/)); the exact numbers could not be read. The RNNLM era repeated the move with POS, lemma and topic inputs. Shi et al. report perplexity falling from 114.79 to 83.59 ([Interspeech 2012](https://www.isca-archive.org/interspeech_2012/shi12_interspeech.html)). Adel et al. found **Brown word clusters**, POS and open-class words to be the most effective factors in code-switching FLMs, with up to 10.8% relative perplexity reduction ([arXiv 1710.01809](https://arxiv.org/abs/1710.01809)). Botha & Blunsom built word vectors as surface-form embedding plus morpheme embeddings, structurally "token + shared factor" ([PMLR v32](https://proceedings.mlr.press/v32/botha14.html)). In the transformer era, Sennrich & Haddow concatenated lemma, POS and morphology embeddings to subword embeddings in NMT encoders, gaining +1.5 BLEU De→En ([arXiv 1606.02892](https://arxiv.org/pdf/1606.02892)). SenseBERT sums 45 supersense embeddings into the input as v = (W + SM)x + p, explicitly so that "the semantic level vectors … shape the input embeddings even for words which are rarely observed" ([arXiv 1908.05646](https://arxiv.org/pdf/1908.05646)).

The nearest modern analogue is **LIME**: E(t) = E_L(t) + Σ_d w_d E_M^d(a_d) with spaCy POS (51 classes) and NER (20) tags, in Gemma-style 500M/1B/2B models trained on 302B tokens ([arXiv 2512.07522](https://arxiv.org/abs/2512.07522)). Headline perplexities improve from 19.72 to 18.50, 14.84 to 14.02 and 12.82 to 12.10, and LIME reports 56%, 45% and 35% fewer tokens to reach baseline accuracy. The gain sits mostly on suffix tokens inside multi-token words. That is exactly where a word-level tag copied to every subword leaks the identity of future pieces. The authors' strictly causal re-evaluation shrinks the accuracy gain to **+0.18 / +0.05 / +0.05 pp**. That test is confounded because the models were trained on non-causal tags, but it is the best available evidence. Searches of arXiv found no transformer-era paper that adds unsupervised Brown or k-means whole-word cluster IDs to token embeddings in LM pretraining. What remains new here is therefore narrow but real: unsupervised, type-level, small-K classes with a causal key, in decoder pretraining.

### n-gram, hash and memory embeddings: a crowded field keyed almost entirely on exact identity

**N-Grammer** is the only LM paper that clusters token embeddings by similarity and uses the cluster IDs to build input embeddings ([arXiv 2207.06366](https://arxiv.org/abs/2207.06366)). It product-quantizes token embeddings into 8 heads × 4K–8K clusters and forms bigram IDs b_i = z_i + k·z_{i−1}. These are hashed into 196K–393K rows, then layer-normed and concatenated. On C4 a 234M transformer improves from 15.32 to 14.79 perplexity with a 343M-parameter N-Grammer, while a 284M dense model reaches 14.70. Raw-token-ID bigrams at matched table size give 15.27–15.50. The cluster-vs-hash comparison is mixed, though: 8K clusters at small width are worse than no clustering, and there are single runs with no error bars.

**Over-Encoding** sums hashed exact 1-, 2- and 3-gram embeddings into the input and finds a log-linear law in table size ([arXiv 2501.16975](https://arxiv.org/abs/2501.16975)):

$$L = 2.6754 - 0.0256\,\log_{10} m .$$

With m = 12.8M rows, a 400M model matches a 1B baseline. That slope is about 0.008 nats per doubling of rows. On this curve, a class code with ≤512 rows gets almost nothing from raw capacity, so any gain must come from the structure of the key.

**Engram** hashes normalized suffix 2- and 3-grams and gates the result into layers 2 and 15. At 27B it improves validation loss from 1.634 to 1.622 and MMLU from 57.4 to 60.4, iso-parameter and iso-FLOP ([arXiv 2601.07372](https://arxiv.org/abs/2601.07372)). Its "tokenizer compression" is a surjection V→V′ by NFKC and lowercasing that cuts a 128k vocabulary by 23%. That compression is the nearest published "class map". It is orthographic rather than distributional, and its removal is among the largest ablation regressions.

The 2026 follow-ups are almost all keyed on exact hashed n-grams. Two explicitly argue for semantic sharing:
- **FactorEngram** complains that Engram parameters "are shared only through hash collisions, which are largely unrelated to semantics". It fixes this with sparse coefficients over a shared learned basis, reaching WikiText perplexity 21.29 versus Engram's 22.29 at 340M ([arXiv 2609.35578](https://arxiv.org/abs/2609.35578)).
- **COUNT** adds a parameter-free distributional embedding: a count-weighted sum of the LM's own unembeddings of likely next tokens. It matches transformers with 46–89% more compute ([arXiv 2610.20456](https://arxiv.org/abs/2610.20456)).

For a unigram history, COUNT's code is a soft distributional cluster signature. Your class code is its hard-clustered, learned-row, word-level counterpart.

The speedrun baseline you plan to beat is the identity-keyed member of this family. Record #62 used an XOR hash of (prev, curr) into 251,520 zero-initialized rows, added to the residual before every block through learned scalars. It was worth 5.1 s and cut steps from 1765 to 1600 ([record README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-01-19_BigramHashEmbedding/README.md)). By record #92 the table had 84.6M rows (≈65B parameters), and removing it costs +35.8 millinats ([ANVIL2 README](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2026-08-30_ANVIL2/README.md)). A search of the repository's issues found no word-class or cluster-keyed attempt ([issue search](https://github.com/KellerJordan/modded-nanogpt/issues?q=cluster%20OR%20%22word%20embedding%22%20OR%20%22word-level%22%20OR%20%22word%20class%22)). What remains new: a word-aligned, semantically clustered key at about K·d ≈ 0.4M parameters, which is 2–5 orders of magnitude smaller than any table in this family.

### The causal prefix-word lookup: MoWE already does the lookup, nobody does the embedding

The closest match for the key is **MoWE**. At every subword it "checks the subsequences ending at t_i (up to 8 tokens back) and takes the routing id of the longest match" against a 1M-entry word dictionary, then maps IDs many-to-one onto 32K experts ([arXiv 2311.10768](https://arxiv.org/abs/2311.10768)). That is a causal prefix-word lookup followed by a coarse code. The differences: the result enters as FFN experts at blocks 5 and 10 of a T5, the sharing is hash-like rather than semantic, and the target is knowledge (TriviaQA 39.4 vs 36.0 for T5.1.1-XL). Sennrich & Haddow and the Syntax-Infused Transformer attach the class of the *whole* word to every subword, which is non-causal ([arXiv 1911.06156](https://arxiv.org/pdf/1911.06156)). Gow-Smith et al. pretrained 29 encoders with word-boundary and intra-word-position embeddings and found "no substantial improvements" ([arXiv 2401.07923](https://arxiv.org/abs/2401.07923)). This negative result means a boundary-only control is needed to show the identity signal, not the "this is a word-so-far" signal, does the work.

Detokenization research explains why the lookup could matter, and also why it could stop mattering. Busigin & Pinter's 12-model study localizes detokenization to the first **6–30% of layers**: attention relays a signal from non-final pieces and the layer-1 MLP composes it ([arXiv 2606.08562](https://arxiv.org/abs/2606.08562)). RoPE models reach 80% gap-closure in 2 layers for 2-piece words and about 5 for 3–4-piece words; learned-PE models need 7–17. Lad et al. find the first layer "an extension of the embedding" whose removal is catastrophic ([arXiv 2406.19384](https://arxiv.org/html/2406.19384v3)). Engram's CKA analysis shows its layer 5 aligning with the baseline's layer ~12 ([arXiv 2601.07372](https://arxiv.org/html/2601.07372v1)). In BLT, a 1-layer byte encoder with hash n-grams beats a 5-layer one without them ([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)). The class code pre-computes a compressed version of exactly what the layer-1 attention+MLP pair produces. What is new: a word-boundary-reset causal key, compressed to ≤512 classes and added at layer 0. No paper combines all three.

### Scaling characterization: the pattern is standard, the measurement is not

"Model improvements only shift the error but do not appear to affect the power-law exponent" dates to Hestness et al. ([arXiv 1712.00409](https://arxiv.org/abs/1712.00409)). Sparsity, precision and MoE granularity are all written as N_eff = f·N with unchanged exponent (Frantar et al., [arXiv 2309.08520](https://arxiv.org/abs/2309.08520); Kumar et al., [arXiv 2411.04330](https://arxiv.org/abs/2411.04330)). At 3.6M parameters, SwiGLU gives ≈1.17×, RoPE ≈1.44× and pre-RMSNorm ≈1.87× ([arXiv 2511.21622](https://arxiv.org/html/2511.21622v1)). Your m ≈ 1.24 is the typical size of a small transformer tweak.

Your own numbers carry a consistency check. For L = E + A N^{−α} with shared α, the multiplier is

$$m = \left(\frac{A_{\text{plain}}}{A_{\text{in}}}\right)^{1/\alpha} = 0.93^{-1/0.395} \approx 1.20,$$

slightly below the directly measured 1.24. The gap is plausibly absorbed by E trading against A, so report E per arm and a joint fit with shared E.

If instead the exponents differ, m(N) = (A/A′)^{1/α} N^{(α′−α)/α}. Two decades of N with m constant to ±5% bound |Δα| ≲ 0.395 · ln 1.05 / ln 100 ≈ **0.004**. That bound is a claim only if bootstrap CIs on Δα back it.

With unchanged FLOPs per parameter, a pure parameter multiplier is a compute multiplier on the Chinchilla frontier, L*_mod(C) = L*_plain(mC), independent of α and β. That holds only if the class arm is also trained compute-optimally.

What is new: no one has measured this multiplier for a class-type input feature. What is not new: that it is constant.

### Auxiliary class objectives: your negative result is the expected one

Class-factored softmaxes were adopted for speed and are at best perplexity-neutral. Shi's survey shows one-level random classes at 227.5 perplexity degrading to 438.6 at five levels ([arXiv 1708.07252](https://arxiv.org/pdf/1708.07252)). CLIMB's coarse POS auxiliaries all had worse perplexity than vanilla, 9.25–9.78 vs 9.21 ([arXiv 2311.08886](https://arxiv.org/abs/2311.08886v1)). Multi-token prediction is "worse than the baseline for small model sizes" ([arXiv 2404.19737](https://arxiv.org/html/2404.19737)). Entities as Experts states the asymmetry directly: an entity loss at the top of the stack leaves perplexity at 19.3 vs 19.6, while mid-stack injection gives 11.0 ([arXiv 2004.07202](https://arxiv.org/abs/2004.07202v2)). Over-Tokenized finds that richer *input* vocabularies help at all sizes, while richer *output* targets hurt small models ([arXiv 2501.16975](https://arxiv.org/abs/2501.16975)). ConceptLM's NTP+NCP without VQ worsens average perplexity from 69.28 to 76.30 ([arXiv 2602.08984](https://arxiv.org/abs/2602.08984)).

There is also an information-theoretic reason your auxiliary loss is redundant. Because κ is a deterministic function of the next word, cross-entropy decomposes as

$$-\log p(w) = -\log p(\kappa(w)) - \log p(w\mid\kappa(w)),$$

so the full softmax already contains the class-prediction signal. An auxiliary weight λ only re-weights a term the loss already has.

What remains new is only the exact 2×2 (class at input × class at output) for word classes in a decoder LM. It is worth an appendix, not a paper.

### Rare-word handling: the literature predicts tail-concentrated gains, and you see uniform ones

Every sharing-based method with a frequency analysis finds gains concentrated on rare tokens:
- FRAGE gains most on WT2, "which contains more rare words" ([arXiv 1809.06858](https://arxiv.org/pdf/1809.06858)).
- AGG helps medium and rare groups ([arXiv 2109.03127](https://arxiv.org/abs/2109.03127v2)).
- Leviathan's shared-codebook inputs cut rare-token perplexity by 81%, "falling to near zero for the most frequent" ([arXiv 2601.22040](https://arxiv.org/pdf/2601.22040)).
- Semantic IDs in recommenders help long-tail items ([arXiv 2306.08121](https://arxiv.org/abs/2306.08121)).

The mechanism is understood. Under heavy-tailed class imbalance, rare-token loss falls slowly, especially under GD ([arXiv 2402.19449](https://arxiv.org/abs/2402.19449v1)), and the preconditioner above is exactly what should speed it. Your relative gain is roughly flat across frequency (1.2–2.3% of word NLL at d=512), which contradicts this prior. That is either a novel finding or a sign that the gain is not coming from sharing at all; the risks section returns to this.

## Eleven close neighbours, none identical

The table below fixes, for each closest work, the key, the unit, causality, the injection site and the added size. The single row that would read "unsupervised word class | whole word, causal prefix | yes | added at layer 0 | K·d" does not exist in the literature we could search.

| Work | Key | Unit / causal? | Injection | Added size | Scale, key number | What they do vs what you do |
|---|---|---|---|---|---|---|
| N-Grammer 2022 ([arXiv](https://arxiv.org/abs/2207.06366)) | Bigram of online PQ k-means cluster IDs | Token / yes | LN + concat at input | 12–109M | 234M: ppl 15.32 → 14.79 | Token-level, self-clustered, bigram-only, 4–8K clusters ×8 heads. You: word-level, external, unigram class, additive, K ≤ 512 |
| LIME 2025 ([arXiv](https://arxiv.org/abs/2512.07522)) | spaCy POS (51) + NER (20) | Word tag on every subword / **no** | Summed into input | 54–145k | 0.5–2B: ppl 19.72 → 18.50; causal +0.05 pp at 1–2B | Supervised bidirectional tags leak future pieces. You: unsupervised, causal by construction |
| MoWE 2023/24 ([arXiv](https://arxiv.org/abs/2311.10768)) | Longest left-context match into a 1M word dictionary → 32K experts | Word / yes | FFN experts, blocks 5 and 10 | Large expert pool | T5-Base: TriviaQA 39.4 vs 36.0 (XL) | Same causal lookup; hash-like sharing, mid-stack experts, knowledge focus. You: semantic classes, input embedding |
| SenseBERT 2019/20 ([arXiv](https://arxiv.org/pdf/1908.05646)) | WordNet supersenses (45), multi-label | Word / encoder | (W + SM)x, tied to aux head | ~45·d | BERT; GLUE 77.9 vs 77.5 | Supervised lexicon, MLM, input and output coupled with no input-only ablation. You: unsupervised, causal LM, separated arms |
| Sennrich & Haddow 2016 ([arXiv](https://arxiv.org/pdf/1606.02892)) | Lemma, POS, morphology, dependency label, B/I/E/O | Word copied to subwords / no | Concat, fixed total width 500 | Small | NMT: De→En BLEU 31.4 → 32.9 | Encoder-side, supervised, non-causal. You: decoder, causal, unsupervised |
| Over-Encoding 2025 ([arXiv](https://arxiv.org/abs/2501.16975)) | Hashed exact 1–3-grams | Token / yes | Summed at input | Up to ~13B | 400M + OE ≈ 1B; L = 2.6754 − 0.0256 log₁₀m | Identity keys, huge tables, not word-aligned. You: semantic key, ~10⁴× smaller |
| Engram 2026 ([arXiv](https://arxiv.org/abs/2601.07372)) | Hashed normalized 2–3-grams; NFKC/lowercase surjection | Token / yes | Gated, layers 2 and 15 | 5.7–18.5B | 27B: val 1.634 → 1.622, MMLU +3.0 | Orthographic class map used only as a hash key. You: distributional classes as a standalone code |
| FactorEngram 2026 ([arXiv](https://arxiv.org/abs/2609.35578)) | Sparse coefficients over a shared basis (uni-, bi-, trigram) | Token / yes | Gated, mid layers | Large | 340M: WikiText ppl 22.29 → 21.29 | Learned soft semantic sharing with gating FLOPs. You: hard, external, interpretable, zero-FLOP |
| COUNT 2026 ([arXiv](https://arxiv.org/abs/2610.20456)) | Count-weighted sum of next-token unembeddings for the longest suffix | Token n-gram / yes | Summed with token embedding | 0 learned (≤797 GB counts) | 60M–1B: ≈46–89% compute-equivalent | Soft distributional signature per n-gram. You: hard word clusters with learned rows |
| ConceptLM 2026 ([arXiv](https://arxiv.org/abs/2602.08984)) | VQ of 4-token chunks of hidden states, N = 64 | Chunk / yes | Concept transformer conditions tokens after layer 1 | 2-layer concept model | GPT-2 124M: ppl 101.94 → 84.75; 1.5B: 29.68 → 26.38 | Contextual learned codes plus an NCP loss. You: static word-type codes, no extra network |
| CoCoMix 2025 ([arXiv](https://arxiv.org/abs/2502.08524)) | Predicted top-k SAE concepts (32,768) | Position / yes | Interleaved continuous concept vector | Predictor + compressor | 1.38B: 21.5% fewer tokens | Hidden-state concepts from a teacher SAE; interleaving beats additive. You: type-level input code |

A few further neighbours sharpen specific claims:
- **KALM** feeds t_i = w_i + Linear(e_i) from a deterministic longest-match entity lookup, plus a next-entity loss. Perplexity gets *worse* at ~100M (20.85 → 22.51) and better at ~300M (20.46 → 17.05), with the arms not separated ([arXiv 2007.00655](https://arxiv.org/pdf/2007.00655)).
- **H-CDLM** uses k-means token clusters in a diffusion LM and reports that a matched **random-cluster control gives no improvement**, with n = 16 clusters optimal and 64 worse ([arXiv 2610.08738](https://arxiv.org/abs/2610.08738)). This is the cleanest published precedent for the random-K control you need.
- **Engram-Nine** finds collision-free tables no better than hashed ones iso-parameter, speculating that "collisions act as implicit regularization" ([arXiv 2601.16531](https://arxiv.org/abs/2601.16531)). This raises the possibility that random classes help too.
- **N-gram PLE** shows per-layer read-out beating input-layer n-gram embedding by about 0.057 nats at equal parameters (1.7140 vs 1.7712–1.7740) ([arXiv 2612.13575](https://arxiv.org/abs/2612.13575)).

The precise novelty claim the literature supports is therefore: an additive, word-level, distributional class code with causal-prefix-word lookup, in decoder pretraining, at about K·d parameters, characterized as an effective-parameter multiplier. The literature does not support "semantic clusters for input embeddings" in general. N-Grammer, FactorEngram and Sennrich & Haddow each own a piece of that.

## Five contributions worth chasing, ranked by novelty times odds

Several controls are preconditions for every contribution below, not contributions themselves:
- **Classes learned from the training split only.** Your oracle classes use the full corpus, and Brown clustering injects bigram statistics, so classes from the validation text leak held-out structure.
- **Count the class parameters in N for the treatment arm.** This is the conservative choice. Pearce & Song show embedding accounting bends small-scale fits ([arXiv 2406.12907](https://arxiv.org/abs/2406.12907)).
- **Fix the training protocol.** Use per-size warmup and tuning, which Porian et al. show can move fitted exponents from ≈0.84 to ≈0.50 ([arXiv 2406.19146](https://arxiv.org/abs/2406.19146)). Report bootstrap CIs on Δα and on m.
- **Report loss in bits per byte** whenever the tokenizer changes.

| Rank | Contribution | Experiments and controls | Publishable if | Main prior-art threat |
|---|---|---|---|---|
| 1 | Semantic sharing adds to exact n-gram identity | Class code on top of the stock bigram hash (speedrun); random classes, same K; N-Grammer-style class-bigram; exact (unclustered) prefix-word table | Class > random at equal K, and class + bigram > bigram, both at > 3σ | FactorEngram, COUNT (soft semantic sharing); N-Grammer mixed cluster-vs-hash |
| 2 | A leakage-free word-level feature, measured as m(N) beyond toy scale | Scale to ~124M–1B (3–4 sizes); train-split classes; LIME-style non-causal copy vs causal prefix, both scored causally | m(N) flat or slowly decaying with CIs; causal gain survives where LIME's vanishes | LIME; ConceptLM/CoCoMix shrinking gains |
| 3 | Mechanism decomposition: detokenization offload vs semantic prior | Single-token-only vs continuation-only; token-level vs word-level classes; B/I/E/O boundary-only control; compare per-bucket profile to a plain 1.24N model | The ablations sum to the full gain and identify which path scales | Busigin & Pinter; Gow-Smith (negative boundary result) |
| 4 | Frequency-resolved D-axis scaling and a test of the β hypothesis | D sweep ≥ 2 decades at fixed large N; per-frequency-bucket learning curves; flat vs nested (hierarchical) classes | Parallel vs diverging per-bucket slopes, matched to theory | Cagnetta–Kang–Wyart; Bahri superclassing |
| 5 | Injection site | Per-layer (speedrun-style lambdas) vs input-only; possibly attention-value injection | Clear Δ at equal parameters | N-gram PLE, FactorEngram, Gemma PLE |

**Contribution 1 is ranked first** because it answers the question the 2026 conditional-memory literature is actually arguing about. Is structured, semantically meaningful sharing among keys better than hash collisions? FactorEngram says yes, with a learned basis. Engram-Nine says collision-free is no better. N-Grammer's 4K-cluster bigrams beat raw-ID hashes at 196K rows (15.26/15.07/15.01 vs 15.36/15.27/15.50), but its 8K-cluster runs reversed that, with no error bars. Your design isolates the variable cleanly because the class code is tiny.

The decisive experiment is the class code stacked on the stock speedrun bigram hash, against the same stack with random classes at the same K. An equal-parameter bigram-hash baseline at K·d is degenerate: with ≤512 rows, each row aggregates tens of thousands of random bigrams. It is a random-class embedding, not the stock 251K–755K-row table. The comparison that matters is therefore at stock table size with the code on top. Two further arms bracket the clustering's value from both sides. An N-Grammer-style class-bigram, hash(κ(π_{t−1}), κ(π_t)), shows whether classes are better used as n-gram keys than as a unigram code. An exact prefix-word table, indexed by π_t itself with no clustering (MoWE's key, as an additive embedding), shows whether clustering helps or merely compresses. If the exact table beats the K-class code at its larger parameter count, the honest framing is "word-aligned keys help", and the classes are a compression device.

The sign trick of PR #299 offers a free contrast. Random ±1 masks are an anti-sharing device ([PR #299](https://github.com/KellerJordan/modded-nanogpt/pull/299)). A semantic class code should be hurt by them where a random-class code is not.

On statistical power, your σ of 0.0012–0.0018 per run means a difference of means at n runs per arm has standard error σ√(2/n). A 3σ detection of Δ = 0.004 needs only n ≈ 2–4. Δ = 0.002 needs n ≈ 10. The lower end of your stage-0 prediction (0.004 nats) is therefore detectable. However, the stage-0 analysis used plain GPT-2 small. Unless it conditioned on bigram-hash features, it cannot account for overlap with the bigram hash, the Smear module and value embeddings, which already give layer 0 the previous token's identity. Gains also stack sub-multiplicatively: four ablation multipliers predicting 3.43× combined measured 1.33× ([arXiv 2511.21622](https://arxiv.org/html/2511.21622v1)). Expect the realized Δ to fall toward the bottom of the 0.004–0.05 range. The speedrun is also scored on wall-clock time, so the word-boundary bookkeeping must run on GPU. The bigram hash itself needed a dedicated "move to GPU" record (#68) ([README](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md)).

**Contribution 2** is the scaling claim itself, made credible. Run 3–4 sizes from 124M toward 1B, with train-split classes, and report m(N) with CIs. Include one head-to-head the literature lacks: LIME-style word-tag-on-every-subword versus your causal prefix code, both trained and scored strictly causally. If the causal code retains a gain where the copied tag's gain is pure leakage, that is a short, citable correction to a Dec 2025 result. The scale question is where most of the risk lives (see the next section).

**Contribution 3** turns the toy observation into a mechanism. The single-token-only arm applies the class code only where π_t = x_t, which is the pure reparameterization and preconditioner. The continuation-only arm applies it only to non-initial pieces, which is the n-gram-like information path. The token-level vs word-level arm runs k-means on BPE tokens (an "N-Grammer unigram") rather than on whole words. A B/I/E/O boundary-only embedding separates the word-so-far signal from identity, given Gow-Smith's null in encoders. Add one control the notes imply but nobody has run, a profile-matching test: train a plain model with 1.24× the parameters and compare its per-frequency-bucket ΔNLL profile to the class arm's. If the two profiles coincide, the class code is functionally "a bit more model". Any excess on rare buckets, absent in the random-class arm, is the semantic-sharing signature.

**Contribution 4** is the physicist's contribution and the most likely to produce a clean null. The next section explains what theory predicts.

**Contribution 5** is engineering. The field has moved to per-layer gated read-out. The speedrun bigram is already injected at every layer through scalars, and N-gram PLE's 0.057-nat input-vs-per-layer gap suggests the class code should be tested both ways. It is worth one table, not a paper.

The **auxiliary loss** belongs in an appendix as the 2×2 confirming the known input/output asymmetry.

## Why the 1.24× multiplier may not survive the trip to 124M

Three independent lines of evidence point toward shrinkage, and the toy setup amplifies all three.

**Gains from similar priors shrink with scale.**
- LIME's relative token savings fall from 56% to 45% to 35% between 500M and 2B, and its causal gains are +0.05 pp at 1B and 2B.
- ConceptLM's relative perplexity gain, computed from its GPT-2 table, falls from **16.9% at 124M to 11.1% at 1.5B** ([arXiv 2602.08984](https://arxiv.org/abs/2602.08984)).
- CoCoMix is non-monotone: 5.8% at 69M, 11.6% at 386M, then **2.7% at 1.38B** ([arXiv 2502.08524](https://arxiv.org/abs/2502.08524)).
- Goodman's class-based n-gram gain halved from 0.2 to 0.1 bits as data grew, "since clustering is a technique for dealing with data sparseness" ([arXiv cs/0108005](https://arxiv.org/abs/cs/0108005)).
- Clark et al.'s routed-MoE law, ∂log L/∂log N = a + c log E with c > 0, formalizes "helps until N_cutoff" ([arXiv 2202.01169](https://arxiv.org/abs/2202.01169)).

Two flat decades below 6.6M parameters do not exclude this pattern above it. Sanderson et al. classify innovations as compute-independent or compute-dependent precisely because small-scale multipliers drift ([arXiv 2505.04075](https://arxiv.org/abs/2505.04075)).

**Detokenization is cheap in deep models and expensive in yours.** A 2-layer model spends essentially all of its depth on what a RoPE model of 12+ layers finishes in about 2 layers for 2-piece words (Busigin & Pinter). Supplying a word-so-far summary at layer 0 relieves a binding constraint in the toy and a slack one at depth. The tokenizer compounds this. With 512 BPE pieces, almost every word is multi-token, so the continuation path, which is the only one carrying new information, covers most positions. Chung & Kim find that above about 24K vocabulary "every common word is already tokenized as a single token" ([arXiv 2508.15390](https://arxiv.org/abs/2508.15390)). At GPT-2's 50k vocabulary, most positions fall in the single-token regime, where the class code is only a preconditioner. The fraction of positions on which the code carries information therefore drops sharply between the toy and the target. That alone predicts a smaller multiplier, independent of any depth argument.

**Uniform gains are the signature of capacity, not sharing.** A shared-gradient mechanism should concentrate gains in the tail, as in Leviathan, FRAGE, AGG and SenseBERT's stated rationale. A flat relative gain is what you would expect if the code simply makes the network behave as if it were 24% larger, e.g. by offloading detokenization. That is precisely the component most likely to fade with depth. The profile-matching test under Contribution 3 settles this directly.

Your step-savings figure (34–49%) needs a caveat. Near a plateau, small loss offsets become large step savings. If L(t) = L_∞ + b t^{−s} and the class arm runs a constant Δ below it, the class arm reaches the baseline's final loss at

$$\frac{t^*}{T} = \left(1 + \frac{\Delta}{b\,T^{-s}}\right)^{-1/s}.$$

With s = 0.3, an offset equal to 25% of the remaining time-reducible gap gives t*/T ≈ 0.48, and 40% gives 0.33. So your 34–49% figure is consistent with a modest constant offset. LIME's "56% fewer tokens" headline has the same inflation. Quote ΔL at matched steps alongside step savings.

### What theory predicts for "hierarchical classes change β"

The memorization and quanta theories put the data exponent in the tail of what must be learned. Hutter's toy model has error

$$\varepsilon(n) = \sum_k f_k(1-f_k)^n \sim n^{-a/(1+a)}\quad\text{for } f_k\propto k^{-(1+a)}$$

([arXiv 2102.04074](https://arxiv.org/abs/2102.04074)). In the quanta model, a capacity-side change that lowers the per-quantum cost produces exactly your observation, a constant N-multiplier with unchanged α_N, and predicts α_D = α_N/(1+α_N) ([arXiv 2303.13506](https://arxiv.org/abs/2303.13506)). For your α_N = 0.395 that gives α_D ≈ 0.28 in both arms. Cabannes et al. show the data term "does not depend on the memory scheme", while the capacity term does ([arXiv 2310.02984](https://arxiv.org/abs/2310.02984)).

With a fixed-K partition, the class-level statistics saturate early. The residual within-class identity learning still follows the word-level Zipf tail, so the asymptotic exponent is unchanged and only the prefactor and the pre-asymptotic phase improve. Cagnetta, Kang & Wyart say this in so many words for hierarchical data: "the hierarchical structure controls the size of the preasymptotic phase," while "the Zipf distribution determines the asymptotic decay" ([arXiv 2505.07067](https://arxiv.org/abs/2505.07067)). Bahri et al. find α_D "insensitive" to the number of superclasses ([arXiv 2102.06701](https://arxiv.org/abs/2102.06701)).

Nesting does not rescue the hypothesis. In the Random Hierarchy Model, a transformer's level-ℓ sample complexity is P_ℓ ∝ v m^{2ℓ+1}, giving L − L_∞ ~ P^{log f/(2 log m)}. Supplying the latents of a fixed number k of levels (flat classes: k = 1; a two-level nested code: k = 2) removes a constant factor of order m^{2k}. That is a horizontal shift of L(D), i.e. a constant data multiplier m_D, under which the gain decays as

$$\Delta L(D) = B D^{-\beta}\big(1 - m_D^{-\beta}\big) \propto D^{-\beta}.$$

The only known way a structural prior changes the exponent is by changing how per-level cost *grows*. Weight sharing across positions takes m^{2ℓ} to m^{ℓ} and doubles the exponent magnitude to log f / log m, whereas locality alone only shifts the curve ([arXiv 2505.07070](https://arxiv.org/abs/2505.07070)). A static, fixed-depth class code does not do this. Only a mechanism that lets class inference be reused recursively, i.e. classes of class sequences at all depths, plausibly would.

The 2026 theory of Cagnetta et al. adds a second, independent argument. The data exponent α_D = γ/(2β_c) is "set purely by language statistics": γ is the decay of conditional entropy with context and β_c is the decay of lag-n token covariance. TinyStories measures γ = 0.34 and β_c = 0.88, giving α_D ≈ 0.19 ([arXiv 2602.07488](https://arxiv.org/abs/2602.07488)). A class code that is a deterministic function of the token stream leaves γ and β_c unchanged, so the theory predicts the same α_D with a different prefactor.

There is one loophole, and it bears on your toy. The γ/(2β_c) branch requires fast learning within the correlation horizon, which the authors say "is clearly architecture-dependent" and expect to fail for shallow networks. A 2-layer model may sit on the architecture-limited branch. There, a class code *could* change the toy's exponent without changing a deep model's.

The prediction is therefore: no β change at scale for flat or fixed-depth nested classes. The diagnostic is per-frequency-bucket learning curves over at least two decades of D. Parallel lines in log-log mean a prefactor; diverging slopes in the tail buckets mean a β change. A cheap side test: compare your measured toy data exponent against 0.19 (Cagnetta et al.) and 0.28 (quanta), which tells you which regime the toy is in.

## Where the evidence is thin

Network policy blocked several primary hosts: ACL Anthology, Semantic Scholar, OpenReview, ar5iv and the GitHub API. Forward-citation chains from N-Grammer, LIME, SenseBERT and Sennrich & Haddow were therefore rebuilt from keyword search and related-work sections, not from exhaustive citation lists. The "no closeness-5 match" verdict is an absence of evidence across many search phrasings, not proof. The most worrying unread source is Feng's 2023 thesis "Improving Word Representations for Language Modeling", which reportedly uses word clusters in character-aware NLMs and may contain input-side cluster experiments. A KTH thesis reports a 15.1% perplexity reduction from POS embeddings in a small decoder on WikiText-2, with unknown tagger causality, and was read only from a snippet. Numbers for Alexandrescu & Kirchhoff (2006), Shi et al. (2012) and Adel et al.'s reported 70-class Brown-cluster RNNLM are snippet-level or unconfirmed.

Several sources contain inconsistencies the researchers flagged:
- **LIME:** the appendix's "13.95% at 500M vs 8.54% at 2B" perplexity reductions equal LIME+1's (next-token-oracle) drops, not LIME's. LIME's own drops compute to about 6.2%, 5.5% and 5.6%. Its causal ablation is confounded by train/test tag mismatch.
- **ConceptLM:** the Table 4 loss ablation does not match Table 1's baselines, so treat it as internally consistent only.
- **Engram vs Over-Encoding:** Engram claims Over-Encoding "fails to yield meaningful improvements" on MoE backbones, which contradicts Over-Encoding's own −0.08 loss on OLMoE. The dispute is probably about iso-parameter framing.
- **arXiv 2511.21622:** the source of the SwiGLU/RoPE multipliers reports internal numeric inconsistencies and uses only 1.6–29M-parameter experiments.
- **Sundararaman et al.:** the arXiv v1 GLUE results (4 of 8 tasks improved) conflict with a later version claiming all tasks.
- **Porian et al.:** the exponent sequence was read from a search summary of a figure.
- **Hestness et al.:** the "intercept, not exponent" claim relies on the abstract plus secondary summaries.

Many 2026 sources are recent preprints:
- **Read only at abstract level:** Chorus, TN-gram, Lngram and Lngram v2, NCP-ArchPreview, and the BabyLM 2025 counter-evidence that MTP can help small models under data limits.
- **Second-hand:** the "DeepSeek-V4.1-Flash allocates 196B parameters to Engram" claim.
- **Single configuration:** the CNN-vs-transformer exponent-doubling result uses one RHM configuration, with no real-text replication.
- **N-Grammer:** single runs without error bars, so its cluster-vs-hash evidence is weak.
- **Speedrun PRs:** content comes from record READMEs and web-rendered discussion pages, not the API.

Your own results carry four flags:
- The implied multiplier from the fitted A ratio (1.20) differs from the measured 1.24.
- Whether class parameters were counted in N is unstated.
- The oracle classes include validation-text statistics.
- The stage-0 Δloss prediction was computed on plain GPT-2 small, not on the speedrun model with its bigram hash, Smear module and value embeddings.

## Conclusion

The literature changes what the idea is *for*. As a "better input embedding" it arrives twenty years late and enters a 2026 field where the input-side tables have 10⁸–10¹¹ parameters. As a probe it is unusually well suited to a question that field cannot answer cleanly with its own tools: does semantic structure in the key matter, beyond identity? A K·d table is too small to win on capacity, so a positive class-vs-random gap at equal K, on top of a stock bigram hash, would be direct evidence that it does. The causal-prefix design also gives a ready-made correction to LIME's leakage-inflated headline.

The theory makes a crisp, falsifiable prediction that your β hypothesis is likely wrong at scale for any fixed-depth class hierarchy. Fixed-depth classes give a data multiplier, not an exponent, because they remove a constant number of levels' worth of sample cost rather than changing how that cost grows with depth. The most informative next experiment is therefore not the speedrun alone. It is the speedrun run with random-class and exact-prefix-word arms, plus a per-bucket profile comparison against a plain model 1.24× larger. Together these determine whether the toy multiplier is semantics, word alignment or borrowed depth, and only the first two are likely to survive at 124M.
