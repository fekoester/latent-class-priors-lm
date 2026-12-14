# Auxiliary class/concept objectives and concept injection in LM training

Scope: what is known (through Dec 2026) about (a) class-factored and hierarchical output layers, (b) auxiliary objectives that predict coarse classes, clusters or concepts, (c) injecting entity, sense, class or concept information at the input or mid-stack, and (d) when coarse-label auxiliary prediction helps or hurts. The goal is to judge how novel this finding is: "adding a K=64 whole-word class code to the input embedding helps (about a 1.24x effective-parameter multiplier), but a next-word-class auxiliary loss (lambda=0.25) is neutral to slightly harmful (harmful at small width, neutral at d=512)."

Closeness rating used throughout:
- **HIGH**: same mechanism, i.e. a coarse word-class or cluster label added at the input, or coarse-label auxiliary prediction in LM training, ideally with an input-versus-output comparison.
- **MED**: same family (concept, entity or sense injection, or coarse or future-target prediction), but a different granularity, architecture or setting.
- **LOW**: background or adjacent work.

Verification status: every number below was read from the primary paper's text (PDF or HTML extracted in this session) unless marked "(abstract/secondary)" or "(unverified)". Hosts blocked in this session: aclanthology.org, proceedings.mlr.press, fit.vut.cz, papers.nips.cc, api.semanticscholar.org, springeropen. As a result, citation chains were followed by search rather than by the Semantic Scholar API.

## Q1. Class-factored and hierarchical softmax: effect on perplexity, not only speed

### Takeaway
In n-gram LMs, word classes improved perplexity by pooling statistics across sparse words. In neural LMs, class-factored and hierarchical outputs were adopted for speed. At best they are perplexity-neutral, and usually they are worse than a full softmax. The loss grows with deeper hierarchies and with non-semantic (random or frequency) clusterings. No source found that a class-factored output improves a neural LM's perplexity over a well-trained full softmax. This fits the toy result: the output side of a neural LM does not lack class information.

### Cited Findings
- **Mikolov et al. 2011** (ICASSP, "Extensions of recurrent neural network language model"). Factorizes the output as P(class|h)·P(word|class,h), credited to Goodman 2001. More than 15x speedup in training and testing. The talk slides give RNN perplexities of 134 / 136 / 131 with 30 / 100 / 1000 frequency-binned classes (Penn Treebank-scale setup), so the number of classes barely moves perplexity. Full-softmax baseline perplexity not verified (host blocked). Closeness: MED. — [slides](https://fit.vut.cz/research/group/speech/public/publi/2011/mikolov_icassp2011_presentation_rnnlm-extension.pdf); [paper](https://fit.vut.cz/research/group/speech/public/publi/2011/mikolov_icassp2011_5528.pdf); [IEEE](https://ieeexplore.ieee.org/document/5947611)
- **Morin & Bengio 2005** (AISTATS). Binary hierarchical softmax with a tree anchored in WordNet. Roughly 200x speedup, but "an obvious increase in PPL" relative to the flat neural LM. Closeness: MED. — [PMLR R5](https://proceedings.mlr.press/r5/morin05a.html); characterized in [Shi 2017, arXiv:1708.07252](https://arxiv.org/pdf/1708.07252)
- **Mnih & Hinton 2008** (NeurIPS, HLBL). Say Morin & Bengio's model "performed considerably worse than its non-hierarchical counterpart in spite of using a word tree created using expert knowledge." Learned, data-driven trees closed most of the gap. Closeness: MED. — [NeurIPS 2008](https://papers.nips.cc/paper/2008/hash/1e056d2b0ebd5c878c550da6ac5d3724-Abstract.html)
- **Shi 2017 survey** (arXiv:1708.07252), class-based LSTM-NNLM (m=100, nh=200) results:

  | Classes | Depth | PPL |
  |---|---|---|
  | uniform random | 1 level | 227.5 |
  | uniform random | 3 levels | 312.8 |
  | uniform random | 5 levels | 438.6 |
  | frequency-binned | 1 level | 249.0 |
  | sqrt-frequency-binned | 1 level | 237.9 |

  The authors explain the loss this way: hard partitions stop the model from "recognizing" similarities across classes, and "the degradation of performance is unavoidable by assigning every word with a unique class or path." They note that classes were historically used "for improving perplexities or increasing speed (Brown et al., 1992; Goodman, 2001b)." Closeness: MED. — [arXiv:1708.07252](https://arxiv.org/pdf/1708.07252)
- **Shi et al. 2013** (EURASIP J. Audio Speech Music Proc.). An RNNLM class-output layer built from word clustering (instead of frequency binning) "improves the convergence obviously" and also "reduces the perplexity and word error rate." This is relative to frequency-binned classes; the comparison with full softmax is unverified (abstract only; host blocked). Closeness: MED. — [EURASIP 2013](https://asmp-eurasipjournals.springeropen.com/counter/pdf/10.1186/1687-4722-2013-22.pdf)
- **Baevski & Auli 2019** (ICLR, "Adaptive input representations"). Extends frequency-banded adaptive-softmax clusters to the input embedding, giving more capacity to frequent words. WikiText-103 perplexity 18.7, 10.5 better than the prior best. With tied adaptive softmax, 61% fewer parameters, and better than character-CNN inputs while training more than 2x faster. Here the input-side cluster structure is about capacity allocation, not class semantics. Closeness: LOW-MED. — [arXiv:1809.10853](https://arxiv.org/abs/1809.10853v2)

### Inferences
- Classes helped n-gram models through statistical sharing, which neural embeddings already provide. On the output side, a class factorization becomes a constraint (a hard partition) rather than a source of information. This is consistent with the toy finding that predicting the next class adds nothing.
- Semantic clusters cost less than random or frequency clusters (Shi 2017; Shi 2013; Mnih & Hinton 2008). The quality of the K=64 clustering probably matters on both the input and the output side.

### Gaps
- Primary perplexity tables were not retrieved for Goodman 2001 ("Classes for fast maximum entropy training"; "A bit of progress in language modeling") or for Brown et al. 1992. From memory and unverified: Brown et al. reported a small perplexity reduction from interpolating a class model with a word trigram.
- No modern (2020-2026) transformer study was found that measures the perplexity of a class-factored softmax against a full softmax.

## Q2. Auxiliary objectives that predict coarse classes, clusters or concepts in LM pretraining

### Takeaway
Pure output-side auxiliary heads that predict coarse or future targets have small, scale-dependent and often negative effects on LM loss at small scale:
- coarse POS-class heads (CLIMB; Enguehard et al.);
- multi-token prediction (Gloeckle et al.; Aynetdinov & Akbik; the Over-Tokenized MTP ablation);
- DeepSeek-V3's MTP leaves bits-per-byte unchanged even at scale.

The concept-level methods with large reported gains (CoCoMix, ConceptLM, ContextLM, Semformer) all feed the predicted or abstract representation back into the token computation. Their own ablations show that the prediction loss alone adds little, and in ConceptLM it hurts when used without the quantizer.

### Cited Findings
- **CLIMB** (Diehl Martinez et al., CoNLL-BabyLM 2023, arXiv:2311.08886).
  - Setup: small BabyBERTa-style MLM trained on about 9.4M words. The masked token's coarse word class is predicted as an extra objective: 3-way NOUN/VERB/OTHER or 10 UPOS classes, taken from an unsupervised POS tagger whose 30 clusters were mapped to UPOS. Each objective has its own linear head and optimizer, and the objectives run either sequentially or as multitask.
  - Table 7: vanilla PPX 9.21, BLiMP 75.48, BLiMP-supp 65.34, (Super)GLUE 70.47. Best multitask variant (10-POS + MLM from the start): PPX 9.30, BLiMP 75.82, GLUE 70.74.
  - **Every POS-auxiliary variant had worse perplexity than vanilla (9.25-9.78).** Downstream changes were within noise. The abstract reports no consistent gains.
  - Closeness: HIGH (coarse word-class auxiliary at small scale; slight perplexity harm). — [arXiv:2311.08886](https://arxiv.org/abs/2311.08886v1)
- **Enguehard, Goldberg & Linzen** (CoNLL 2017, arXiv:1706.03542). An LSTM LM (D=50, about 60k Wikipedia sentences) jointly trained with a binary coarse label (subject-verb agreement number): "we do not obtain clear improvements in perplexity from jointly training the LM with agreement." There was a possible small benefit only at aux weight r=0.01, which they re-ran with 20 seeds. Closeness: HIGH-MED. — [arXiv:1706.03542](https://arxiv.org/abs/1706.03542)
- **Multi-token prediction** (Gloeckle et al., Meta, ICML 2024, arXiv:2404.19737). Six sizes from 0.3B to 13B.
  - Fig. 3 caption: "Multi-token prediction models are worse than the baseline for small model sizes, but outperform the baseline at scale."
  - MBPP pass@1 (n=1 / n=2 / n=4 heads): 0.3B 1.8 / 1.7 / 1.0; 0.6B 4.7 / 4.6 / 3.0; 13B 26.0 / 30.5 / 30.5.
  - On 7B natural-language benchmarks, 2-token prediction is about on par and 4-token "suffers a performance degradation."
  - Closeness: MED (canonical "auxiliary future prediction hurts small models"). — [arXiv HTML](https://arxiv.org/html/2404.19737)
- **Aynetdinov & Akbik** (ACL 2025, arXiv:2505.22757), "Pre-Training Curriculum for Multi-Token Prediction." The abstract says "prior work has shown that smaller language models (SLMs) struggle with the MTP objective."

  | Size | Metric | NTP | Static MTP |
  |---|---|---|---|
  | 1.3B | MiniPile BPB (lower is better) | 1.08 | 1.18 |
  | 1.3B | LAMBADA BPB | 1.34 | 1.57 |
  | 1.3B | BLiMP | 71.80 | 67.07 |
  | 3B | MiniPile BPB | 1.03 | 1.11 |
  | 3B | BLiMP | 74.93 | 71.34 |

  Curricula narrow the gap but do not close it. Closeness: MED. — [arXiv HTML](https://arxiv.org/html/2505.22757v1); [ACL](https://aclanthology.org/2025.acl-long.1243)
- **Over-Tokenized Transformer, MTP ablation** (ICML 2025, arXiv:2501.16975). On OLMoE-1.3B trained on 500B tokens: "Limited by model capacity, MTP shows no improvement, as well as its stronger version MTP-DS." Combined with input over-encoding, MTP-DS added 1.3% downstream "although it slightly sacrifices the loss gains" of over-encoding. Closeness: MED-HIGH. — [arXiv:2501.16975](https://arxiv.org/abs/2501.16975)
- **DeepSeek-V3** (arXiv:2412.19437, Dec 2024), MTP ablation. The sequential MTP module receives the embedding of the true next token and is discarded at inference.

  | Model | Pile BPB | MMLU | HumanEval | GSM8K |
  |---|---|---|---|---|
  | Small MoE (15.7B total / 2.4B active, 1.33T tokens), baseline | 0.729 | 50.0 | 20.7 | 25.4 |
  | Small MoE, with MTP | 0.729 | 53.3 | 26.8 | 31.4 |
  | Large MoE (228.7B / 20.9B active, 540B tokens), baseline | 0.658 | 67.5 | 44.5 | — |
  | Large MoE, with MTP | 0.657 | 66.6 | 53.7 | — |

  LM loss does not improve at either scale; the gains are downstream only. Closeness: MED. — [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- **Future Summary Prediction** (Mahajan et al., FAIR/Mila/CMU, arXiv:2510.14751, ICLR 2026). An auxiliary head predicts a summary of a long future window, either a bag of tokens or a learned reverse-LM embedding. At 3B and 8B it reports gains of up to about 5% on math and code over NTP and MTP. Hand-crafted summaries struggle when the future contains irrelevant content. (abstract/secondary) Closeness: MED. — [arXiv:2510.14751](https://arxiv.org/abs/2510.14751)
- **Token Order Prediction** (Zuhri et al., arXiv:2508.19228, 2025). Says MTP "shows inconsistent improvements" and "does not improve performance of small language models" on generative tasks. Proposes a ranking auxiliary loss. (abstract) Closeness: MED. — [arXiv:2508.19228](https://arxiv.org/pdf/2508.19228)
- **CoCoMix** (Tack et al., Meta FAIR, arXiv:2502.08524, Feb 2025; ICLR 2026).
  - Mechanism: predicts top-k sparse-autoencoder (SAE) concepts from the hidden state. The SAE is a TopK SAE on GPT-2 124M layer 6 with 32,768 concepts, selected by attribution. A compressed continuous concept vector is interleaved into the hidden-state sequence.
  - Scale: 69M, 386M and 1.38B models; 200B OpenWebText tokens (ablations use 20B).
  - At 1.38B it matches NTP with 21.5% fewer tokens (about 43B fewer).
  - Average perplexity (NTP / knowledge distillation / CoCoMix): 69M 61.8 / 58.5 / 58.2; 386M 24.2 / 23.4 / 21.4; 1.38B 18.6 / 18.5 / 18.1.
  - Ablation at 69M: concept prediction alone gives a "modest reduction in perplexity"; insertion alone has "limited impact"; both together work best. Interleaving beats additive intervention (h ← h + c). Predicting raw hidden states directly hurts.
  - Note: the gain over NTP shrinks in relative terms at 1.38B.
  - Closeness: HIGH-MED (closest modern "predict concept + inject concept" study, with a prediction/injection ablation). — [arXiv](https://arxiv.org/abs/2502.08524); [HTML](https://arxiv.org/html/2502.08524); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/59056767478c7df64e6250eadfeb0a04-Paper-Conference.pdf)
- **ConceptLM / Next Concept Prediction** (Liu et al., arXiv:2602.08984, Feb 2026).
  - Mechanism: token hidden states in chunks of k=4 are vector-quantized into a discrete concept vocabulary. **The codebook size is N=64, the same as the toy K=64**, with S codebooks equal to the number of heads. A 2-layer concept-level transformer predicts the next concept, and tokens are conditioned on the predicted concept, inserted after layer 1 (Pythia) or before layer 1 (GPT-2).
  - Scale: GPT-2 124M-1.5B and Pythia 70M-410M from scratch, up to 300B tokens; continual pretraining of an 8B Llama.
  - Headline: the same performance as the largest base model with 76% of the tokens or 63% of the parameters.
  - **The perplexity gain shrinks with scale** (GPT-2 average PPL, baseline → ConceptLM): 124M 101.94 → 84.75; 355M 52.57 → 40.51; 774M 36.35 → 29.61; 1.5B 29.68 → 26.38. At 1.5B, ContextLM (25.93) beats ConceptLM.
  - **Loss ablation** (Table 4; Pythia-160M, 30B tokens; average PPL):

    | Losses | Avg PPL | Wikitext PPL |
    |---|---|---|
    | NTP only, with the concept architecture | 69.28 | 34.30 |
    | NTP + NCP, without VQ | 76.30 (worse) | 35.95 |
    | NTP + VQ | 75.64 | 33.66 |
    | All three | 68.13 | 33.45 |

    Authors: "The independent using of either LVQ or LNCP leads to a performance drop." Caveat: the Table 4 numbers do not match Table 1 (Pythia-160M baseline average PPL 67.87, ConceptLM 34.23), so the training setups apparently differ. Treat the ablation as internally consistent only.
  - The authors also state that MTP models "do not yield superior performance at scales below 3B."
  - Closeness: HIGH-MED. — [arXiv:2602.08984](https://arxiv.org/abs/2602.08984)
- **ContextLM** (Dai et al., arXiv:2510.20280, Oct 2025; PMLR vol. 306 / ICML 2026). Adds a next-context prediction objective: a predictor forecasts the next chunk's embedding, and the token LM is built on top of the context embeddings. GPT-2 and Pythia up to 1.5B, 300B tokens. Reaches baseline perplexity "using 39% fewer parameters." Closeness: MED. — [arXiv:2510.20280](https://arxiv.org/abs/2510.20280v3)
- **Semformer** (Yin et al., EMNLP 2024, arXiv:2409.11143).
  - Mechanism: trainable planning tokens inserted in the sequence, supervised to predict an autoencoder's latent for the upcoming tokens.
  - Setup: 125M GPT-2-config model on OpenWebText (100k steps × 512 × 1024).
  - Wikitext perplexity: Transformer 37.5, Transformer + pause tokens 35.9, Semformer 35.6.
  - Aux weight α chosen from {0.1, 0.5, 1.0}: 0.5 is best for perplexity, 0.1 better for in-context learning.
  - Summarization +0.5 to +1.3 ROUGE-1. Single seed.
  - Closeness: MED. — [arXiv HTML](https://arxiv.org/html/2409.11143v1); [ACL](https://aclanthology.org/2024.emnlp-main.1039)
- **Large Concept Models** (LCM team, Meta, arXiv:2412.08821, Dec 2024). A "concept" is a sentence embedding in SONAR space. 1.6B ablations (MSE regression, diffusion, quantized SONAR) and a 7B model, reported to beat Llama-3.1-8B zero-shot on XLSum (secondary report). It replaces token-level modeling rather than adding an auxiliary. Closeness: LOW. — [arXiv:2412.08821](https://arxiv.org/html/2412.08821v2); [InfoQ](https://www.infoq.com/news/2025/01/meta-large-concept-model)
- **Dynamic Large Concept Models** (ByteDance Seed et al., arXiv:2512.24617, Dec 2025). Learned variable-length concept segmentation and reasoning in the compressed concept space. At compression R=4: up to 34% fewer FLOPs, reallocated to a larger backbone, and +2.69% average over 12 zero-shot benchmarks. (abstract/secondary) Closeness: LOW. — [arXiv:2512.24617](https://arxiv.org/abs/2512.24617)
- **NCP-ArchPreview** (arXiv:2609.10715, Sep 2026). 8.9B model trained jointly on next-token and next-concept prediction, with concepts from product quantization. A third-party summary claims it matched a 7B baseline's loss with about 51.3% of the tokens (unverified). Closeness: MED. — [arXiv](https://arxiv.org/abs/2609.10715); [Pith](https://pith.science/paper/2609.10715)
- **SenseBERT** (Levine et al., AI21, ACL 2020, arXiv:1908.05646).
  - Adds masked-word supersense prediction (45 WordNet supersenses) as an auxiliary task. **It also injects supersense information into the input**: v_input = (W + S·M)x + p, where M is a static 0/1 map from a word to its allowed supersenses and S is shared with the supersense output head.
  - GLUE: SenseBERT-base 77.9 vs BERT-base 77.5 (on par). WiC: SenseBERT-large 72.14, +2.5 over BERT-large. Supersense WSD (frozen): +10 points (base), +12 (large).
  - No ablation separating input injection from output prediction was found.
  - Closeness: HIGH (closest prior combining a static word→coarse-class map at the input with coarse-class prediction at the output).
  - — [arXiv:1908.05646](https://arxiv.org/pdf/1908.05646)
- **Yamaguchi et al.** (EMNLP 2021, arXiv:2109.01819). Replacing MLM entirely with coarse-label prediction of the masked token, such as First Char (29 classes) or Token Type (4 classes): BERT-base GLUE average First Char 76.7 vs MLM 77.6; BERT-medium 75.7 vs 76.1. A coarse target alone is almost as good as full-vocabulary MLM for downstream fine-tuning. This is an encoder/downstream result, not LM perplexity. Closeness: MED. — [arXiv:2109.01819](https://arxiv.org/pdf/2109.01819)
- **ERNIE 1.0** (Baidu, arXiv:1904.09223, 2019). Changes the masking granularity (output target) to phrases and entities, not input injection. Ablation on 10% of the corpus, XNLI dev/test: word-level masking 77.7 / 76.8; + phrase 78.3 / 77.3; + entity 78.7 / 77.6. Full model 78.4 test vs BERT 77.2. Closeness: LOW-MED. — [arXiv:1904.09223](https://arxiv.org/pdf/1904.09223)
- Other 2026 latent-auxiliary preprints:
  - Hierarchical Latent Prediction (HiLP, arXiv:2608.05806): adds a higher-level latent to next-latent prediction; claims gains on code and multi-step reasoning. Closeness: LOW-MED.
  - LightMTP (arXiv:2610.06031): latent MTP head with at most 1% extra parameters. Closeness: LOW.
  - Token-Superposition Training (arXiv:2605.06546): trains on bags of contiguous tokens with a multi-hot cross-entropy loss, then switches back to normal training; up to 2.5x less pretraining time at 10B-A1B. Closeness: LOW-MED.
  - Sources (abstracts only): [HiLP](https://arxiv.org/abs/2608.05806); [LightMTP](https://arxiv.org/abs/2610.06031); [TST](https://arxiv.org/abs/2605.06546)
- **Hierarchical continuous diffusion LMs** (H-CDLM, Ollu & Komodakis, arXiv:2610.08738, Oct 2026). Diffuses tokens jointly with coarse k-means clusters of pretrained token embeddings, about 130M parameters, so clusters act on both the input and the target side. n=16 clusters was optimal; n=64 and others were worse. Generative perplexity 73.6 → 49.4 on LM1B. **A matched random-cluster control gives no improvement.** Diffusion, not autoregressive. Closeness: MED. — [arXiv:2610.08738](https://arxiv.org/abs/2610.08738)
- **Next-Concept Modeling** (Kumbong et al., Stanford/Together, arXiv:2610.14162, Oct 2026). Coarse-to-fine generation of a residual-VQ code hierarchy for parallel text generation; aimed at sampling speed, not auxiliary pretraining. Closeness: LOW. — [arXiv:2610.14162](https://arxiv.org/abs/2610.14162)

### Inferences
- Across 2017-2026, a coarse-label or future-target prediction head attached only to the final representation tends to be neutral or harmful for LM loss at small scale: CLIMB, Enguehard et al., Gloeckle et al., Aynetdinov & Akbik, Over-Tokenized MTP, and ConceptLM's NTP + NCP without VQ. Where it helps, it helps downstream or at larger scale (Gloeckle 13B, DeepSeek-V3).
- The "concept" methods that report large efficiency gains all add a pathway that feeds the abstraction back into token prediction (interleaving, planning tokens, concept-layer conditioning). Their ablations attribute most of the gain to that pathway. This matches the toy result where input injection helps and the output-side auxiliary does not.
- ConceptLM's choice of N=64 codes and its sharply shrinking gains with scale (17.19 → 3.30 average-PPL reduction from 124M to 1.5B) suggest the toy 1.24x multiplier may also shrink with width. This is an untested prediction.

### Gaps
- No paper was found that runs the exact 2x2 design (class code at input yes/no × class prediction head yes/no) in an autoregressive LM. SenseBERT, KALM and CoCoMix combine both; CoCoMix ablates them but with SAE concepts, not word classes.
- For ConceptLM, ContextLM, FSP and HiLP, the scale trends of the auxiliary-only variants were not extracted.

## Q3. Knowledge, entity and sense injection at the input: what gains, at what scale?

### Takeaway
Input-side or mid-stack injection of entity, sense, linguistic-class or n-gram embeddings improves knowledge-heavy tasks and often LM perplexity, from LSTM scale up to 1B+. The cleanest controlled evidence is Entities as Experts and Over-Tokenized Transformer:
- In Entities as Experts, an entity-prediction loss attached only at the top of the stack does not improve LM, while injecting entity representations mid-stack roughly halves perplexity.
- In Over-Tokenized Transformer, richer input vocabularies help at every size, while richer output targets hurt small models.

Caveat: many entity-injection gains come with 100M-400M extra embedding parameters.

### Cited Findings
- **Entities as Experts** (Févry et al., Google, EMNLP 2020, arXiv:2004.07202), Table 1 on masked-hyperlink data:

  | Model | Params | Token acc | PPL |
  |---|---|---|---|
  | MM-base | 110M | 45.0 | 19.6 |
  | MM-large | 340M | 53.4 | 10.3 |
  | No-EaE (entity-prediction head only at the top) | 366M | 45.0 | 19.3 |
  | EaE-unsup | 366M | 46.9 | 16.9 |
  | EaE (supervised entity memory mid-stack) | 367M | 56.9 | 11.0 |

  Quote: "the signal coming from the entity linking loss does not benefit language modeling when it is applied at the top of the transformer stack only." Closeness: HIGH (near-direct analogue of "output-side auxiliary doesn't help, injection does," with matched parameters). — [arXiv:2004.07202](https://arxiv.org/abs/2004.07202v2)
- **KALM** (Rosset et al., Microsoft, arXiv:2007.00655, 2020).
  - Mechanism: GPT-2-style decoder. A dictionary lookup (longest surface n-gram → most popular entity, deterministic) gives a parallel entity sequence. The input is t_i = w_i + Linear(e_i), and a next-entity prediction loss (max-margin) is added at the output.
  - Results:

    | Model | Net / embedding params | WikiText-103 PPL | LAMBADA acc |
    |---|---|---|---|
    | GPT-2 base | 90M / 38M | 20.85 | 33.73 |
    | KALM base | 90M / 458M | 22.51 (worse) | 40.26 |
    | GPT-2 large | 304M / 51M | 20.46 | 42.63 |
    | KALM large | 304M / 471M | 17.05 | 49.14 |

  - LAMA improves 40-80% at both sizes.
  - Note: perplexity is worse at about 100M and better at about 300M with injection plus auxiliary combined. Input and output were not ablated separately.
  - Closeness: HIGH. — [arXiv:2007.00655](https://arxiv.org/pdf/2007.00655)
- **KnowBERT** (Peters et al., EMNLP 2019, arXiv:1909.04164). Entity linker plus knowledge attention and recontextualization inserted between upper BERT-base layers: Wikipedia between layers 10-11, WordNet between 11-12. "Earlier experiments with KnowBert-WordNet in a lower layer had worse perplexity."
  - Masked-LM PPL: BERT-base 5.5, BERT-large 4.5, KnowBert-Wiki 4.3, KnowBert-WordNet 4.1, KnowBert-W+W 3.5.
  - Adds 141M-406M frozen entity-embedding parameters.
  - Caveat from the paper: entity embeddings "contain lexical information ... that will make the masked LM predictions significantly easier."
  - Closeness: MED. — [arXiv:1909.04164](https://arxiv.org/pdf/1909.04164)
- **ERNIE (Tsinghua)** (Zhang et al., ACL 2019, arXiv:1905.07129). TransE knowledge-graph entity embeddings fused with token states in a knowledge encoder, plus a denoising entity auto-encoder objective. BERT-base scale. FewRel F1: BERT 84.89 → ERNIE 88.32. TACRED F1: BERT 66.00 → ERNIE 67.97. Closeness: MED. — [arXiv:1905.07129](https://www.arxiv.org/pdf/1905.07129); [repo](https://github.com/thunlp/ERNIE)
- **LUKE** (Yamada et al., EMNLP 2020, arXiv:2010.01057). Entities as extra input tokens with their own embeddings: 128M entity-embedding parameters on top of RoBERTa-large (355M). Ablation without entity inputs: CoNLL-2003 F1 94.3 → 92.9 (−1.4); SQuAD dev EM 89.8 → 89.2 (−0.6). Closeness: MED. — [arXiv:2010.01057](https://arxiv.org/abs/2010.01057)
- **Over-Tokenized Transformer** (Huang et al., ByteDance Seed, ICML 2025, arXiv:2501.16975).
  - Over-Encoding adds hashed hierarchical n-gram embeddings to the input token embedding.
  - Synthetic CFG: 3-gram input encoders help at both 2.4M (d=128) and 85M (d=768), while 3-gram output decoders "improve performance for larger models but degrade it for smaller ones."
  - Real data (OLMo2-151M/400M/1B, 400B tokens): the 400M model with a 128x input vocabulary matches the 1B baseline's training loss. Loss falls log-linearly with input-vocabulary size.
  - Explanation offered: finer output supervision can be "burdensome (e.g., for smaller models suffering from severe underfitting)."
  - Closeness: HIGH for the input/output asymmetry and the width dependence; MED for the mechanism (n-gram rather than class codes). — [arXiv:2501.16975](https://arxiv.org/abs/2501.16975)
- **Sennrich & Haddow 2016** (WMT, arXiv:1606.02892). Linguistic input features (lemma, POS, dependency label, morphology, subword tags) as extra encoder embeddings. Dev perplexity 47.3 → 46.2 (En→De) and 54.9 → 52.9 (De→En). BLEU: +1.5 De→En (31.4 → 32.9), +0.6 En→De, +1.0 En→Ro. Most features help individually. Closeness: HIGH-MED. — [arXiv:1606.02892](https://arxiv.org/abs/1606.02892)
- **Sundararaman et al. 2019** (arXiv:1911.06156). A trainable POS embedding added to each BERT token embedding during fine-tuning beats BERT-base on 4 of 8 GLUE tasks, with the largest gain on CoLA. The syntax-infused Transformer gets +0.7 BLEU on WMT14 En-De (up to +1.99 on a data subset). A 2021 CEUR version claims gains on all GLUE tasks, which conflicts with v1. Closeness: HIGH-MED. — [arXiv:1911.06156](https://arxiv.org/abs/1911.06156); [CEUR 2021](https://ceur-ws.org/Vol-3052/short21.pdf)
- **Shi, Wiggers & Jonker 2012** (Interspeech). RNNLM with extra input features (POS, lemma, topic, socio-situational setting) on Dutch spoken data. Baseline perplexity 114.79 → 83.59 with POS + socio-situational + lemma. Unverified: whether the POS tags at test time used information about the current word. Closeness: HIGH-MED. — [ISCA](https://www.isca-archive.org/interspeech_2012/shi12_interspeech.html)
- **Alexandrescu & Kirchhoff 2006** (NAACL short, "Factored Neural Language Models"). Word factors (POS, morphological classes) as neural-LM inputs "significantly reduce perplexity on sparse-data tasks" relative to backoff, standard neural and factored LMs; speech-recognition gains were slight. Numbers not retrieved. Closeness: HIGH-MED. — [ACL Anthology N06-2001](https://aclanthology.org/N06-2001/)
- **Wu et al. 2012** (COLING/IWSLT). Factored RNNLMs with morphological and syntactic input factors. Numbers not retrieved. Closeness: MED. — [COLING 2012](https://aclanthology.org/www.mt-archive.info/Coling-2012-Wu-2.pdf)
- **Augmented Transformer** (arXiv:1910.13634, 2019). POS-encoding module on encoder and decoder inputs: more than 5% average test-perplexity improvement over the vanilla Transformer on En-Zh translation (secondary snippet). Closeness: MED. — [arXiv:1910.13634](https://arxiv.org/pdf/1910.13634)
- **Latent Thought Models** (Kong et al., ICML 2025, arXiv:2502.01567). Per-sequence latent vectors inferred by variational Bayes condition a Transformer decoder; claims better sample and parameter efficiency than autoregressive models. The reported perplexity figure differs between arXiv versions (5.58 vs 3.05 at 76M parameters). Closeness: LOW-MED. — [arXiv:2502.01567](https://arxiv.org/abs/2502.01567)

### Inferences
- Gains from input-side injection appear from tiny RNNs (2006-2012) up to 1B-class transformers (Over-Tokenized, ConceptLM). Earlier entity work was mostly at BERT-base and BERT-large scale. Where a deterministic word→label map is injected (SenseBERT, KALM, Sennrich & Haddow, Shi et al., Over-Encoding), the label is a function of the input tokens. So any gain is a re-parameterization or inductive bias, not new information. This makes such gains comparable to "effective parameters." Over-Tokenized states it directly: 400M with over-encoding ≈ a 1B baseline, about a 2.5x multiplier from n-gram tables, larger than the toy's 1.24x from 64 classes.
- With external knowledge-base entity embeddings (KnowBERT, ERNIE-THU, LUKE), part of the gain is imported knowledge and extra parameters, so they are not clean comparisons for a pure "class code."

### Gaps
- No clean 2023-2026 decoder-LM study was found that adds only a coarse word-class embedding (K of about 16-256) to the input and reports perplexity scaling. This looks open or under-reported. Closest: SenseBERT (45 supersenses, encoder, combined with output prediction), Over-Encoding (n-grams, not classes), H-CDLM (clusters in diffusion LMs, both sides), ConceptLM (64-code VQ of hidden states, not of word identity).

## Q4. When does auxiliary coarse-label prediction help or hurt? Is "input injection helps, output-side auxiliary doesn't" a known pattern?

### Takeaway
Yes. The pattern is documented in several separate literatures, though never stated as a general law for word-class codes in autoregressive LMs:
- **NMT:** Nădejde et al. 2017 found that interleaving or conditioning on CCG supertags beats predicting them in a multitask head. Sennrich & Haddow found input features help.
- **Entity LMs:** Entities as Experts found a top-of-stack entity loss gives no LM gain, while mid-stack injection gives a large one.
- **Vocabulary scaling:** Over-Tokenized Transformer found input-side enrichment helps at all sizes, while output-side finer targets or MTP hurt small or capacity-limited models.
- **Concept LMs:** CoCoMix and ConceptLM ablations attribute gains mainly to the injection pathway.

The scale dependence (harmful when small, neutral or positive when large) is also well documented for output-side auxiliary losses (Gloeckle et al. 2024; Aynetdinov & Akbik 2025; Over-Tokenized CFG). The usual explanations are capacity competition and underfitting in small models.

### Cited Findings
- **Nădejde et al. 2017** (WMT, arXiv:1702.01147). Target-side CCG supertags: "the multitask approach does not improve BLEU scores for German→English" and gives +0.6 BLEU for Romanian→English, whereas interleaving supertags in the decoder sequence improves both language pairs more. "Conditioning the prediction of words on their corresponding CCG supertags is what sets SNMT apart from the multitasking approach." Abstract: "a tight coupling of words and syntax improves translation quality more than multitask training." Closeness: HIGH. — [arXiv:1702.01147](https://arxiv.org/abs/1702.01147v2)
- **Entities as Experts** (above): an entity loss at the top only leaves perplexity at 19.3 vs 19.6, while injection gives 11.0. Closeness: HIGH. — [arXiv:2004.07202](https://arxiv.org/abs/2004.07202v2)
- **Over-Tokenized Transformer** (above): "scaling up input vocabulary solely keeps improving model, while larger output vocabulary may be harmful to smaller models." The proposed mechanism is that the input embedding's job is feature encoding, where more is better, while the output's job is the granularity of supervision, which burdens underfitting models. Closeness: HIGH. — [arXiv:2501.16975](https://arxiv.org/abs/2501.16975)
- **Gloeckle et al. 2024 and Aynetdinov & Akbik 2025** (above): auxiliary future-token heads are worse than baseline for small models (0.3B-0.6B in Gloeckle; still worse at 1.3B-3B in Aynetdinov's setup) and help only at larger scale. Closeness: MED. — [arXiv:2404.19737](https://arxiv.org/html/2404.19737); [arXiv:2505.22757](https://arxiv.org/html/2505.22757v1)
- **CLIMB 2023 and Enguehard et al. 2017** (above): coarse word-class or agreement auxiliary heads give no perplexity gain, and CLIMB shows slight harm at about 10M words. Closeness: HIGH. — [arXiv:2311.08886](https://arxiv.org/abs/2311.08886v1); [arXiv:1706.03542](https://arxiv.org/abs/1706.03542)
- **CoCoMix and ConceptLM ablations** (above): the prediction-only variant gives a modest gain (CoCoMix) or a loss (ConceptLM NTP + NCP without VQ: average PPL 69.28 → 76.30). The combination with injection or conditioning is needed. Closeness: HIGH-MED. — [arXiv:2502.08524](https://arxiv.org/html/2502.08524); [arXiv:2602.08984](https://arxiv.org/abs/2602.08984)
- **KALM** (above): injection plus entity-prediction auxiliary raised perplexity at about 100M (20.85 → 22.51) and lowered it at about 300M (20.46 → 17.05). Same direction of scale dependence as the toy auxiliary loss, but confounded because input and output were changed together. Closeness: HIGH-MED. — [arXiv:2007.00655](https://arxiv.org/pdf/2007.00655)
- **Wu, Zhang & Ré** (ICLR 2020, arXiv:2005.00944). Theory and experiments on a shared module with task-specific heads. Negative transfer is governed by model capacity, task covariance (alignment) and the optimization scheme. When shared capacity is limited, tasks compete. Aligning task embeddings gave +2.35% average on 5 GLUE tasks over BERT-large. Closeness: MED (theoretical basis for "small width → auxiliary competes for capacity"). — [arXiv:2005.00944](https://arxiv.org/abs/2005.00944); [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2020-03-01-multi_task_transfer_learning)
- **Standley et al.** (ICML 2020, arXiv:1905.07553). Multitask performance can degrade enough that independent small networks do better. Transfer affinity is a weak predictor of multitask compatibility. Closeness: LOW-MED. — [arXiv:1905.07553](https://arxiv.org/abs/1905.07553v1)
- **Du et al. 2018** (arXiv:1812.02224). Auxiliary losses can turn harmful during training. Proposes gating the auxiliary by the cosine similarity of main and auxiliary gradients, which "can drop the worst-case scenarios." ForkMerge (Jiang et al. 2023, arXiv:2301.12618) finds negative transfer is not strongly correlated with gradient conflict. Closeness: LOW-MED. — [arXiv:1812.02224](https://arxiv.org/pdf/1812.02224); [arXiv:2301.12618](https://arxiv.org/pdf/2301.12618)
- **Counter-evidence: Aynetdinov & Akbik**, "Babies Learn to Look Ahead: Multi-Token Prediction in Small LMs" (BabyLM workshop 2025, pp. 566-577). Uses the BabyLM baseline setup with linear MTP heads (adding about 8-16M parameters). The abstract reports that MTP gains "persist" under tight data limits on zero-shot and downstream tasks. So small-model harm from auxiliary future prediction is not universal: it may depend on the data regime (overfitting versus underfitting) and on curricula. Results tables not read (abstract-level only). Closeness: MED. — [ACL Anthology](https://aclanthology.org/2025.babylm-main.41)
- **Bertinetto et al.** (CVPR 2020, "Making Better Mistakes", arXiv:1912.09393). Hierarchy-aware losses (HXE, soft labels) that reward coarse-class correctness trade top-1 accuracy for mistake severity, e.g. HXE α=0.1: 30.72% top-1 error; α=0.6: 34.50%. Follow-up work says these mostly add low-severity mistakes. This is a vision analogue: coarse-label auxiliary pressure costs fine-grained accuracy. Closeness: LOW-MED. — [arXiv:1912.09393](https://arxiv.org/abs/1912.09393v2); [ECCV 2022 HAF](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840249.pdf); [arXiv:2104.00795](https://arxiv.org/pdf/2104.00795)
- **H-CDLM 2026** (above): semantic k-means clusters help a diffusion LM, but a random-cluster control does not. Gains depend on cluster semantics, not on the extra pathway itself. Closeness: MED. — [arXiv:2610.08738](https://arxiv.org/abs/2610.08738)

### Inferences
Why the toy auxiliary loss fails while the input code succeeds:
1. **Information:** the next word's class is a deterministic function of the next word. The full-softmax cross-entropy already contains the class-prediction signal, since it decomposes into a class term plus a within-class term. So an auxiliary loss with λ=0.25 mostly re-weights the class part of the existing loss, and the model gets nothing new (cf. Q1).
2. **Capacity:** at small width, the extra head and its gradient compete for the shared representation (Wu et al. 2020; the underfitting argument in Over-Tokenized; Gloeckle's small-model penalty). This fits "slightly hurts at small d, neutral at d=512."
3. **Input injection:** the code is also a function of the input, but it gives an explicit, pre-factored feature that the model otherwise has to compute. This saves capacity, consistent with "effective-parameter" framings (Over-Encoding about 2.5x; ConceptLM 63% of the parameters).

On novelty: the general asymmetry is known in adjacent forms, as listed above. What appears not to be published is the specific controlled result for autoregressive transformer LMs:
- a small number (K=64) of whole-word class codes added to the input embedding, measured as an effective-parameter multiplier across widths;
- against the matched next-class auxiliary loss.

SenseBERT (encoder, combined) and KALM (entities, combined, about 100M-300M) are the closest priors that mix both arms without separating them.

Testable prediction from the literature: the input-code benefit should shrink as width grows (ConceptLM and CoCoMix gains shrink with scale; Over-Encoding gains diminish under MoE). The auxiliary loss may become slightly positive for downstream metrics, but not for perplexity, at larger scale (DeepSeek-V3: bits-per-byte unchanged, downstream up).

### Gaps
- No paper found that runs the exact 2x2 ablation (class code at input × class-prediction auxiliary) across widths for decoder LMs.
- No theory found that specifically predicts an "effective-parameter multiplier" for deterministic input features. The closest is Over-Encoding's log-linear input-vocabulary law.
- Semantic Scholar citation-graph traversal was blocked, so citation chains (CoCoMix, LCM, MTP, Semformer, ERNIE, LUKE) were followed by keyword search. Some 2025-2026 follow-ups may have been missed, especially BabyLM 2025/2026 papers on auxiliary objectives (e.g. "Exploring Auxiliary Objectives through Multi-Task Learning for Small-Data Language Model Pretraining", BabyLM 2026, [ACL Anthology](https://aclanthology.org/2026.babylm-main.38/), not readable here because the host was blocked) and "Babies Learn to Look Ahead: Multi-Token Prediction in Small LMs" (BabyLM 2025, reports MTP gains under severe data constraints; [ACL Anthology](https://aclanthology.org/2025.babylm-main.41); abstract-level only).
- Prototype Language Models (Ley et al., arXiv:2607.00510, Jul 2026; 130M-1.6B, up to 50B tokens; clustering objectives that anchor prototypes; downstream within 2.5 points of or above dense baselines). Whether its auxiliary clustering competes with LM loss was not determined. — [arXiv:2607.00510](https://arxiv.org/abs/2607.00510)

### Closeness-rated source index (for the report writer)
- **HIGH:**
  - Entities as Experts 2020
  - Over-Tokenized Transformer 2025
  - Nădejde et al. 2017
  - CLIMB 2023
  - SenseBERT 2020
  - KALM 2020
  - CoCoMix 2025 (HIGH-MED)
  - ConceptLM 2026 (HIGH-MED)
  - Enguehard et al. 2017 (HIGH-MED)
  - Sennrich & Haddow 2016 (HIGH-MED)
  - Sundararaman et al. 2019 (HIGH-MED)
  - Shi et al. 2012 (HIGH-MED)
  - Alexandrescu & Kirchhoff 2006 (HIGH-MED)
- **MED:**
  - Gloeckle et al. 2024
  - Aynetdinov & Akbik 2025
  - DeepSeek-V3 MTP 2024
  - Future Summary Prediction 2025
  - Token Order Prediction 2025
  - ContextLM 2025
  - Semformer 2024
  - NCP-ArchPreview 2026
  - H-CDLM 2026
  - KnowBERT 2019
  - ERNIE-THU 2019
  - LUKE 2020
  - Yamaguchi et al. 2021
  - Wu, Zhang & Ré 2020
  - Mikolov 2011
  - Morin & Bengio 2005
  - Mnih & Hinton 2008
  - Shi 2017
  - Shi et al. 2013
  - Wu et al. 2012
  - Augmented Transformer 2019
- **LOW / LOW-MED:**
  - Large Concept Models 2024
  - Dynamic LCM 2025
  - Next-Concept Modeling 2026
  - ERNIE-Baidu 2019
  - Baevski & Auli 2019
  - Latent Thought Models 2025
  - HiLP 2026
  - LightMTP 2026
  - Token-Superposition 2026
  - Standley et al. 2020
  - Du et al. 2018
  - ForkMerge 2023
  - Bertinetto et al. 2020
  - Prototype LMs 2026
  - Byte Latent Transformer 2024 (hierarchical byte patches; matches Llama 3 at 8B under training-FLOP control with up to 50% fewer inference FLOPs; [arXiv:2412.09871](https://arxiv.org/abs/2412.09871))
