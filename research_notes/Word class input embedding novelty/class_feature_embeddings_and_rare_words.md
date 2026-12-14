# Prior Work on Class, Cluster and Linguistic-Factor Input Embeddings in Neural LMs, and on Rare-Word Handling

Idea being assessed ("the idea"): the input embedding is e_t = E_token[t] + C[class(w)], where class(w) is one of K = 64..512 whole-word clusters (Brown-style or distributional). For a multi-token BPE word, the class is looked up for the causal prefix word spelled so far. Claimed toy results: an effective-parameter multiplier of about 1.24, constant from 46k to 6.6M parameters, with relative gain roughly uniform across word frequency.

**Closeness scale** (used throughout):
- **5:** same mechanism and setting: an additive embedding of an unsupervised cluster ID at the input of a causal LM, measured on pretraining loss or scaling.
- **4:** additive class or tag embedding in LM pretraining, but with a supervised tagger, a non-causal design, or a different objective.
- **3:** feature or factor embeddings at the input of an NLM or NMT model (concatenated or summed), or many-to-one or n-gram keyed extra input tables.
- **2:** parameter-sharing or compositional embedding schemes without semantic classes, or class information used only on the output or loss side.
- **1:** background.

**Access limits during this research:** these hosts were blocked by the session's network policy, so their full texts could not be read: aclanthology.org, aclweb.org, api.semanticscholar.org, t2r2.star.titech.ac.jp, diva-portal.org, d-nb.info and vannevar.ece.uw.edu. Citation-chain traversal through Semantic Scholar was therefore impossible. I used arXiv full texts (downloaded and read), the arXiv API, and search snippets instead. Numbers marked "(snippet)" were not read in the primary PDF.

---

## Q1. Factored neural LMs (Alexandrescu & Kirchhoff 2006 and follow-ups): which factors, and what gains?

### Takeaway
Adding embeddings of word factors (POS, stems, morphological tags, affixes, Brown clusters, lemmas) at the input of neural LMs is a 2006-era idea. It was developed through the RNNLM era (2012–2015), mostly for sparse-data, morphologically rich, speech or code-switching settings. It gave sizeable perplexity gains in small-data regimes, but none of these papers studied scaling, transformers or subword tokenization.

### Cited Findings
- **Alexandrescu & Kirchhoff (NAACL-HLT 2006 short paper, "Factored Neural Language Models").**
  - The FNLM maps both words and explicit word factors into a continuous space for prediction. Factors include shape features (affixes, capitalization, hyphenation) and annotations such as POS classes, which let the model generalize across words sharing a feature. — [ACL Anthology N06-2001](https://aclanthology.org/N06-2001/); [UWEE Tech Report](https://vannevar.ece.uw.edu/techsite/papers/refer/UWEETR-2006-0014.html)
  - It "significantly reduces perplexity on sparse-data tasks" compared with standard backoff models, standard NLMs and factored (n-gram) LMs. It also builds representations for unknown words from known factors. Preliminary ASR experiments show "slight improvements". — [ACL Anthology N06-2001](https://aclanthology.org/N06-2001/)
  - Data was LDC CallHome Egyptian Colloquial Arabic and a Turkish task. The best Turkish FNLM used only factors (morphological tag, stem, case, etc.). — (snippet) [ACL Anthology N06-2](https://aclanthology.org/N06-2.pdf)
  - The extracted perplexity tables were garbled and could not be verified. Closeness 3.5: the same additive or concatenated factor-embedding idea, in a Bengio-style feed-forward NLM.
- **Shi, Wiggers & Jonker (Interspeech 2012), "Towards RNN LMs with linguistic and contextual features".** POS tags, lemmas, topic and socio-situational setting were used as RNNLM input features. Baseline perplexity 114.79 fell to 83.59 with POS + socio-situational + lemma. Best word-prediction accuracy was 23.11% with all four features and 500 hidden units. — (snippet) [ISCA Archive](https://www.isca-archive.org/interspeech_2012/shi12_interspeech.html); [VU research portal](https://research.vu.nl/en/publications/towards-recurrent-neural-networks-language-models-with-linguistic/). Closeness 3.
- **Wu et al. (IWSLT 2012), "Factored RNN LM in TED lecture transcription".** Input is built from multiple word factors (stems, lemmas, POS). Absolute WER fell 0.4–0.8 points over RNNLM and n-gram LMs on IWSLT TED. English only. — (snippet) [ACL Anthology 2012.iwslt-papers.11](https://aclanthology.org/2012.iwslt-papers.11). Closeness 3.
- **Adel, Vu & Schultz (ACL 2013) on code-switching.** POS tags and language ID were added at the RNNLM input, together with FLMs. Integrating POS "leads to significant perplexity reductions". The combined model cut perplexity by 37.8% (dev) and 32.7% (eval) relative to an n-gram LM on SEAME. — (snippet) [ACL 2013 Adel PDF](https://aclanthology.org/www.mt-archive.info/10/ACL-2013-Adel.pdf)
  - A search summary also reported a code-switching RNNLM study that fed Brown word clusters (reportedly 70 classes), POS and language ID as extra inputs, with the largest perplexity reductions when they were combined. UNVERIFIED: the exact paper and the number of classes were not confirmed. The result list included [arXiv 1809.01962](https://arxiv.org/pdf/1809.01962) (Code-switched LMs using dual RNNs) and [Interspeech 2014, Adel et al.](https://www.isca-archive.org/interspeech_2014/adel14b_interspeech.html). Closeness 3 if confirmed.
- **Adel, Vu, Kirchhoff, Telaar & Schultz (IEEE TASLP 2015; arXiv 1710.01809).** Factors tested in (n-gram) FLMs: words, POS, Brown word clusters, open-class words, and k-means or spectral clusters of RNNLM word embeddings. "Brown word clusters, part-of-speech tags and open-class words are the most effective at reducing the perplexity." The best LM cut SEAME evaluation perplexity by up to 10.8% relative and mixed error rate by 3.4% relative. — [arXiv 1710.01809](https://arxiv.org/abs/1710.01809). Closeness 2.5, because the clusters are factors in a backoff FLM, not a neural input.
- **Botha & Blunsom (ICML 2014), "Compositional Morphology for Word Representations and Language Modelling".**
  - Word vectors are an additive (linear) composition of sub-word factors, and the surface form is itself one factor ("We include the surface form of a word as a factor itself"). In other words: word embedding = surface-form embedding + morpheme embeddings.
  - Used in log-bilinear LMs, it reduces perplexity across several languages and gives up to +1.2 BLEU in MT into morphologically rich languages. About 900k types and over 100M tokens. — [PMLR v32](https://proceedings.mlr.press/v32/botha14.html); [arXiv 1405.4273](https://ar5iv.labs.arxiv.org/html/1405.4273)
  - Closeness 3.5: structurally "token embedding + shared-factor embedding", with morphemes as the factor.
- **Collobert et al. (2011), "NLP (almost) from scratch".** Brown cluster path prefixes were fed through lookup tables as input features. The authors report their learned embeddings perform at least as well as Brown clusters. — [arXiv 1103.0398](https://arxiv.org/pdf/1103.0398). Closeness 2.
- **Class-based output layers are a different use and should not be confused with input classes.**
  - Shi et al. (EURASIP 2013) used Brown clustering for an RNNLM class-based output layer, which improved convergence, perplexity and WER. — [EURASIP J. ASMP 2013-22](https://asmp-eurasipjournals.springeropen.com/counter/pdf/10.1186/1687-4722-2013-22.pdf)
  - Botros et al. (Interspeech 2015) trained output classes with a predictive criterion. — [ISCA](https://www.isca-archive.org/interspeech_2015/botros15_interspeech.pdf)
  - Closeness 2.
- **Singh, Greenberg, Oualil & Klakow (COLING 2016).** Rare-word embeddings induced by sub-word similarity search cut rare-word perplexity by up to 50% in a log-bilinear LM. A related thesis reports that adding word-cluster information "at a word level" further improved the model (thesis full text inaccessible). — [ACL Anthology C16-1194](https://aclanthology.org/C16-1194/); [LSV PDF](https://www.lsv.uni-saarland.de/wp-content/publications/2016/coling2016.pdf). Closeness 2.5.

### Inferences
- The core operation "add or concatenate an embedding of a coarse word class to the word embedding at the LM input" has been published repeatedly since 2006, including with Brown clusters specifically (code-switching FLM and RNNLM work). The basic mechanism is not novel. Novelty, if any, must come from:
  - the setting: modern causal transformer pretraining with BPE;
  - the causal-prefix handling of multi-token words;
  - unsupervised clusters at small K;
  - the scaling or effective-parameter characterization;
  - the frequency analysis.
- The pre-2016 gains were reported in small-data settings (Arabic and Turkish CallHome, SEAME, Dutch or English speech corpora). None tested whether the benefit persists as model size grows.

### Gaps
- Exact FNLM perplexity numbers from Alexandrescu & Kirchhoff (2006) could not be read (ACL Anthology blocked; snippet numbers garbled).
- The corpus used by Shi et al. (2012) was not confirmed (inferred to be Dutch CGN from the authors' affiliation; unverified).
- The Brown-cluster RNNLM input-feature paper with about 70 classes was not pinned down.

---

## Q2. Brown-cluster, k-means, POS or morphological features as inputs to NMT and transformer-era LMs, including pretraining

### Takeaway
- **Encoder-side factors in NMT and transformers:** consistent small gains (+0.6 to +2 BLEU).
- **Encoder PLMs (BERT family):** linguistic signals mostly go to auxiliary objectives or fine-time fusion, not input embeddings. Exception: SenseBERT sums supersense-class embeddings into the input.
- **Closest published analogue: LIME (Dec 2025).** It sums POS and NER tag embeddings into token embeddings of 500M–2B decoder-only models and reports pretraining-efficiency gains. However, its tags come from a bidirectional tagger, and under strictly causal evaluation its gains nearly vanish.
- No transformer-era paper was found that adds unsupervised Brown or k-means whole-word cluster IDs to token embeddings in LM pretraining.

### Cited Findings
**NMT factors**
- **Sennrich & Haddow (WMT 2016; arXiv 1606.02892), "Linguistic Input Features Improve NMT".**
  - Method: separate embeddings for lemma, subword BIES tags, morphological features, POS and dependency labels are concatenated with the (sub)word embedding. The total embedding size is fixed at 500 to control parameters.
  - Subword handling: word-level features are copied to all subword units of a word. This is not causal, but it is used encoder-side.
  - En↔De results: De→En dev perplexity 47.3 → 46.2 and newstest2016 BLEU 31.4 → 32.9 (+1.5). En→De perplexity 54.9 → 52.9, BLEU +0.6.
  - En→Ro: +1.0 BLEU.
  - Single features: POS alone gave De→En perplexity 47.3 → 46.9 and BLEU 31.4 → 32.4. Morphological features gave En→De BLEU 27.8 → 28.9. Gains are "not fully cumulative".
  - With synthetic data, De→En perplexity went 45.2 → 44.1 and BLEU 37.5 → 38.5.
  - Source: [arXiv 1606.02892](https://arxiv.org/pdf/1606.02892) (full text read). Closeness 3.
- **Armengol-Estapé, Costa-jussà & Escolano (RANLP 2021; arXiv 2004.08053), "Factored Transformer".** Each factor has its own embedding layer. Factor embeddings are combined (summed or concatenated), then positional encoding is added. +0.8 BLEU on IWSLT De→En and +1.2 BLEU on FLoRes En→Ne. The journal version concludes the gains come from linguistic rather than semantic (linked-data) features. — [arXiv 2004.08053](https://arxiv.org/abs/2004.08053v2); [Springer MT journal](https://link.springer.com/article/10.1007/s10590-021-09264-2). Closeness 3.
- **Sundararaman et al. (arXiv 1911.06156, 2019), "Syntax-Infused Transformer and BERT".** POS (from a tagger), case and subword-position feature embeddings were learned jointly with token embeddings. +0.7 BLEU on full WMT14 En-De, up to +1.99 BLEU on data subsets. BERT-base+POS beat BERT-base on 4 of 8 GLUE tasks (arXiv v1). — [arXiv 1911.06156](https://arxiv.org/pdf/1911.06156). Closeness 3.
- **Nadejde et al. (2017; arXiv 1702.01147).** CCG supertags in NMT (target-side interleaving and source factors). — [arXiv 1702.01147](https://arxiv.org/abs/1702.01147). Closeness 2.

**Encoder PLMs**
- **SenseBERT (Levine et al., ACL 2020; arXiv 1908.05646).**
  - Input is v_input = (W + S M) x + p. S holds embeddings of the 45 WordNet supersenses, and M is a static 0/1 word→allowed-supersense matrix. Each word's input therefore gets the sum of its allowed supersense-class embeddings added during pretraining.
  - The authors' stated motivation is rare words: "the semantic level vectors in S … shape the input embeddings even for words which are rarely observed."
  - It is combined with a supersense-prediction objective (S tied to the output head). No isolated input-side ablation on MLM loss was found.
  - Source: [arXiv 1908.05646](https://arxiv.org/pdf/1908.05646) (full text read). Closeness 4: class embedding summed into token input during pretraining, but with a supervised lexicon, BERT MLM, and multi-class per word.
- **LIMIT-BERT (Zhou et al., Findings EMNLP 2020; arXiv 1910.14296).** Linguistic multi-task objectives (POS, constituency and dependency parsing, span and dependency SRL) plus linguistic masking. It is not an input-embedding method. — [arXiv 1910.14296](https://arxiv.org/pdf/1910.14296). Closeness 1.5.
- **SemBERT (Zhang et al., AAAI 2020; arXiv 1909.02209).** SRL label embeddings are fused with BERT representations for downstream tasks (fine-tuning stage, not pretraining input). This is from my own knowledge of the paper; only the title and ID were confirmed via the arXiv API. — [arXiv 1909.02209](https://arxiv.org/abs/1909.02209). Closeness 2.
- **ChineseBERT (Sun et al., ACL 2021; arXiv 2106.16038).** Glyph and pinyin embeddings are concatenated with the character embedding, passed through an FC "fusion embedding", then position embeddings are added, in pretraining. Reports gains with fewer training steps. — [arXiv 2106.16038](https://arxiv.org/pdf/2106.16038). Closeness 3: type-level side features fused at pretraining input.
- **CLIMB (Diehl Martinez et al., BabyLM 2023; arXiv 2311.08886).** Coarse word-class prediction ([VERB, NOUN, OTHER], then 10 UPOS) as an objective curriculum, on the output side. Results were mixed and not consistently better than the baseline. — [arXiv 2311.08886](https://arxiv.org/abs/2311.08886v1). Closeness 2.
- **BabyLM 2025 (arXiv 2510.20475).** A sub-token "n-hot" encoding of in-vocabulary substrings is passed through a linear layer and summed with the token embedding. POS is used only for analysis. — [arXiv 2510.20475](https://arxiv.org/html/2510.20475). Closeness 2.5.

**Decoder-only pretraining (closest analogue)**
- **LIME (Sztwiertnia, Friedrich, Kersting, Schramowski & Deiseroth; arXiv 2512.07522, Dec 2025).** Full text read: [arXiv 2512.07522](https://arxiv.org/abs/2512.07522). Closeness 4.5: the nearest published analogue in mechanism and setting, but it uses supervised tags, is non-causal, and has no scaling-law framing.
  - *Mechanism:* E(t_i) = E_L(t_i) + Σ_d w_d E_M^d(a_{i,d}), i.e. a weighted sum of metadata embeddings added to token embeddings.
  - *Tags:* spaCy POS (|C| = 51) and NER (|C| = 20), with w_pos = w_ner = 1. Linguistic (spaCy) pre-tokenization is aligned to SentencePiece subwords, so each subword carries its word's tags.
  - *Setup:* Gemma-style 500M, 1B and 2B models trained on 302B DCLM-baseline tokens.
  - *Parameter overhead:* +54,528, +72,704 and +145,408 parameters (0.011%, 0.008%, 0.006%).
  - *Table 6 results:*

    | Model size | Baseline ppl | LIME ppl | Token-accuracy gain |
    |---|---|---|---|
    | 500M | 19.72 | 18.50 | +1.01 pp |
    | 1B | 14.84 | 14.02 | +1.01 pp |
    | 2B | 12.82 | 12.10 | +1.03 pp |

  - *Token savings:* 56.35% fewer tokens to reach the baseline's final accuracy at 500M; 44.64% at 1B; 34.76% at 2B. The authors note "a modest reduction in relative gains … as model size increases".
  - *Where gains concentrate:* the largest gains are on suffix tokens inside multi-token words (e.g. "ing", "ly"), entity-group tokens and digits. Single-token words gain about 0.7%.
  - *Leakage caveat (crucial):* tags come from bidirectional spaCy run over the full sequence. The authors acknowledge "the absence of strict causality in our training experiments". Under a strictly causal re-evaluation (App. A.10, Table 16), the accuracy gain shrinks to:
    - 500M: 41.458 → 41.640 (+0.18 pp)
    - 1B: 44.756 → 44.803 (+0.05 pp)
    - 2B: 46.379 → 46.430 (+0.05 pp)

    The model was trained on non-causal tags, so this is confounded by train/test mismatch.
  - *LIME+1:* uses the next token's tags, an explicit oracle. Perplexity 5.77, 4.73 and 4.28.
  - *Reporting inconsistency:* the appendix text says "perplexity reductions more pronounced at 500M (13.95%) than at 2B (8.54%)". These numbers equal LIME+1's absolute perplexity drops in Table 6, not LIME's. LIME's own relative drops compute to about 6.2%, 5.5% and 5.6%.
- **Swedish theses (KTH, 2025).** POS embeddings were added (concatenated and projected) to a small transformer decoder on WikiText-2. About a 15.1% perplexity reduction was reported. Tagger causality is unknown. — (snippet) [KTH DiVA thesis](https://kth.diva-portal.org/smash/get/diva2:1996063/FULLTEXT01.pdf). Closeness 4, but unreviewed, tiny scale and leakage unknown.

**Negative search results (2023–2026)**
- arXiv API abstract searches found 0 hits for each of:
  - "Brown clusters" with BERT;
  - "Brown clusters" with transformer;
  - "word clusters" with pretraining;
  - "part-of-speech embeddings" with "language model".
- Many web-search phrasings likewise returned no paper adding unsupervised cluster-ID embeddings to transformer LM pretraining. Phrasings tried: cluster embedding, class embedding, word class features, Brown clusters + transformer or BERT, k-means cluster ID + GPT, coarse-grained token embedding, type-level lexical features, hierarchical token IDs.
- This is a search-process observation (absence of evidence), not a citable finding. The nearest transformer-era hits were tangential, e.g. XLM-P soft language-cluster prompts for multilingual pretraining. — [arXiv 2306.07610](https://arxiv.org/html/2306.07610.pdf)

### Inferences
- **Causality is a real differentiator for the idea.**
  - Sennrich & Haddow and LIME both assign a word-level label to every subword of the word. In a causal LM this leaks the identity or class of the whole word, including its future pieces, into early subwords.
  - LIME's own causal ablation suggests most of its reported gain may come from that leak. With causal tags, the gains at 1B and 2B are about +0.05 pp accuracy.
  - The idea's "class of the causal prefix word spelled so far" avoids this by construction. That is a defensible methodological novelty, and also a reason to expect smaller gains than LIME's headline numbers.
- **The idea decomposes into two parts.**
  - For single-token words, C[class(w)] is a deterministic function of the token id. It is a reparameterization of the embedding table with semantically tied parameters (like SenseBERT's S M term or a semantic QR trick). Any benefit comes from optimization and sharing.
  - For multi-token words, the prefix-word class depends on previous tokens. It behaves like a many-to-one, semantically clustered n-gram feature, closer to N-grammer, Over-Encoding or Engram (see Q3).
- **Unsupervised whole-word clusters avoid tagger dependence.** POS tagging requires context (and hence lookahead), while unsupervised clusters are type-level. No transformer-era pretraining paper using Brown or k-means whole-word clusters at the input was found.

### Gaps
- Full texts of SemBERT, the Factored Transformer and the KTH theses were not read (ACL Anthology and DiVA blocked).
- LIME's causal-evaluation perplexities (vs. accuracy) were not extracted.
- I could not traverse citation chains (papers citing Sennrich & Haddow 2016 or LIME) because Semantic Scholar was blocked. A recent workshop paper may exist that the search engines did not surface.

---

## Q3. Embedding-sharing and compositional schemes (hash, QR, ALBERT, adaptive input, cluster-based init or tying, Cluster-CBOW, frequency-aware sharing, n-gram tables)

### Takeaway
There are two well-developed families:
- **Parameter-sharing or compositional embeddings** (hashing, QR, codes, factorized or frequency-banded dims). These save memory and, recently, have been shown to help rare tokens via shared gradients.
- **Extra keyed input tables** (n-gram, hashed, cluster-bigram, compressed-token n-grams). These improve LM loss with a log-linear scaling law and are now used in production-scale models.

The idea sits between them: a semantic (cluster) many-to-one key, summed into the input. The closest structural relatives are N-Grammer (cluster-ID bigrams), Engram (surjective token-canonicalization before n-gram lookup) and Semantic IDs in recommender systems.

### Cited Findings
**Compositional and shared embeddings**
- **Hash embeddings (Svenstrup, Hansen & Winther, NeurIPS 2017; arXiv 1709.03933).** Each token is k hashed component vectors from a shared pool plus k learned importance weights. Standard and hashing-trick embeddings are special cases. Performance is at least the same as regular embeddings across tasks. — [arXiv 1709.03933](https://arxiv.org/abs/1709.03933). Closeness 2.
- **Compositional embeddings via complementary partitions / QR trick (Shi, Mudigere, Naumov & Yang, KDD 2020; arXiv 1909.02107).** Parameters drop from O(|S|D) to as low as O(√|S| D), and the method beats the hashing trick. The partitions are arbitrary (index-based), not semantic. — [arXiv 1909.02107](https://arxiv.org/pdf/1909.02107). Closeness 2.5: the idea is a "semantic-partition" analogue.
- **Mixed-dimension embeddings (Ginart et al., arXiv 1909.11810)** and **tensorized embeddings (Hrinchuk et al., arXiv 1901.10787)** are frequency-aware or compressed embedding variants (IDs verified via the arXiv API). — [arXiv 1909.11810](https://arxiv.org/abs/1909.11810); [arXiv 1901.10787](https://arxiv.org/abs/1901.10787). Closeness 1.5.
- **KD discrete codes (Chen et al., ICML 2018; arXiv 1806.09464)** and **deep compositional codes (Shu & Nakayama, ICLR 2018; arXiv 1711.01068).** Token embedding = composition of learned discrete code embeddings (IDs and titles verified; result numbers not extracted). — [arXiv 1806.09464](https://arxiv.org/abs/1806.09464); [arXiv 1711.01068](https://arxiv.org/abs/1711.01068). Closeness 2.5: learned many-to-one codes, used for compression.
- **ALBERT (arXiv 1909.11942).** Factorized embedding (V×E then E×H). — [arXiv 1909.11942](https://arxiv.org/abs/1909.11942). Closeness 1.
- **Adaptive input representations (Baevski & Auli, ICLR 2019; arXiv 1809.10853).** Words are assigned to frequency clusters that set the embedding dimension. WikiText-103 perplexity 18.7. On Billion Word, input/output-layer parameters fall 23% with higher accuracy, and 61% fewer when tied with an adaptive softmax. — [arXiv 1809.10853](https://arxiv.org/abs/1809.10853v2). Closeness 2: frequency clusters set capacity, not shared semantic vectors.
- **DeFINE (Mehta et al., ICLR 2020; arXiv 1911.12385).** Hierarchical group transformation from a low-dim embedding. Roughly halves Transformer-XL parameters with minimal loss, and gives a 6–20% perplexity drop vs. adaptive input at matched settings. — [arXiv 1911.12385](https://arxiv.org/abs/1911.12385v2). Closeness 1.5.
- **Anchor & Transform (Liang et al., arXiv 2003.08197).** Sparse combination of anchor embeddings. Within 2 perplexity points on PTB with 5× fewer parameters. — (snippet) [arXiv 2003.08197](https://arxiv.org/pdf/2003.08197). Closeness 2.
- **Leviathan (Batley & Saha, NeurIPS 2026; arXiv 2601.22040).** Read: [arXiv 2601.22040](https://arxiv.org/pdf/2601.22040). Closeness 3: shared-codebook input embeddings that improve pretraining loss, but with index-based sharing and the opposite frequency profile to the idea.
  - The input embedding is replaced by base-b compositional codebooks over the token index plus a spline/CP map, with an untied output head.
  - At 200M–1.2B on the Pile, at 1.2B it gives 8.4% lower validation perplexity and needs 2.1× fewer tokens to reach the baseline's final loss.
  - "Gains [are] concentrated in rare tokens, where continuous parameterization reduces perplexity by 81%, falling to near zero for the most frequent."
  - The sharing is explicitly non-semantic ("regardless of their semantic relationship").

**Cluster-based initialization or replacement**
- **Cluster-CBOW (Feng et al., AACL 2020).** Infrequent input and output words in CBOW are replaced by their cluster embedding (clustercat, 600 clusters). The resulting embeddings initialize an LSTM LM on 50-language LM data, with LM results in Tables 6 and 8 (values not retrieved). — [ACL Anthology 2020.aacl-main.10](https://aclanthology.org/2020.aacl-main.10/); [GitHub README](https://github.com/yukunfeng/cluster-cbow/blob/master/README.md). Closeness 3: cluster sharing for rare words feeding an LM, but as initialization, not an additive term.
- **Feng et al. (CoNLL 2019, K19-1086).** Injecting word-level information into the softmax of character-aware NLMs beats input-side gating, averaging and concatenation, across 14 languages. Feng's 2023 Tokyo Tech thesis "Improving Word Representations for Language Modeling" covers cluster usage (full text blocked). — [ACL Anthology K19-1086](https://aclanthology.org/K19-1086/); [JNLP 2023](https://www.jstage.jst.go.jp/article/jnlp/30/1/30_156/_article). Closeness 2.5.
- **Welch, Mihalcea & Kummerfeld (EMNLP 2020; arXiv 2009.14109).** In-domain pretrained, frozen input embeddings improve low-compute LMs (AWD-LSTM, PTB). The benefit grows with the number of rare words. — [arXiv 2009.14109](https://arxiv.org/pdf/2009.14109). Closeness 2.

**Extra keyed input tables (n-gram, cluster, compressed-token)**
- **N-Grammer (Roy et al., arXiv 2207.06366, 2022).** Read: [arXiv 2207.06366](https://arxiv.org/pdf/2207.06366). Closeness 3.5: online-learned token clusters keyed into extra input embeddings, improving LM perplexity, but on bigrams of latent clusters and concatenated.
  - *Mechanism:* product-quantizes the input embeddings per head into k cluster IDs (4K or 8K), forms bigrams of cluster IDs, hashes them into a 196K or 393K table, then layer-norms and concatenates with the unigram embedding.
  - *C4 results (16 layers, d = 1024, 1M steps):*

    | Model | Params | Test ppl |
    |---|---|---|
    | Transformer | 234M | 15.32 |
    | Transformer-L | 284M | 14.70 |
    | Primer | 234M | 15.10 |
    | N-Grammer (8K clusters, 393K bigram table) | 343M | 14.79 |
    | Raw-token-bigram variant (no clusters) | 246–284M | 15.27–15.50 |

  - The authors note it "may be more efficient … to cluster the uni-gram vocabulary directly".
- **Over-Tokenized Transformer / Over-Encoding (Huang et al., ICML 2025; arXiv 2501.16975).** Read: [arXiv 2501.16975](https://arxiv.org/html/2501.16975v2). Closeness 3.
  - Input = tied 1-gram embedding + hashed 2-gram and 3-gram embeddings, with up to m = 12.8M rows (sliced and projected).
  - Log-linear law: L = 2.6754 − 0.0256·log10(m).
  - OLMo2-400M with OE-12.8M matches the 1B baseline's training loss. At 1B the loss gain is 0.12–0.14.
  - OLMoE-1.3B: loss 2.554 → 2.472. OLMoE-7B: 2.305 → 2.229.
  - No per-frequency analysis, and no mention of class or cluster embeddings.
- **Engram (DeepSeek-AI, arXiv 2601.07372, Jan 2026).** Read: [arXiv 2601.07372](https://arxiv.org/html/2601.07372v1). Closeness 3.5 for the many-to-one canonicalization step, which is a crude non-semantic "class" map.
  - A surjective "tokenizer compression" P: V → V′ collapses tokens by normalized textual equivalence (NFKC, lowercasing), a 23% vocabulary reduction for a 128k tokenizer.
  - Then suffix 2-gram and 3-gram canonical IDs are multi-head hashed into tables, concatenated, context-gated with the hidden state, and inserted at layers 2 and 6 (not at the input).
  - Tokenizer compression is one of the three ablated components whose removal causes the largest validation-loss regressions.
  - Engram-27B beats iso-parameter and iso-FLOP MoE baselines.
- **Byte Latent Transformer (Pagnoni et al., arXiv 2412.09871, Dec 2024).** Read: [arXiv 2412.09871](https://arxiv.org/abs/2412.09871). Closeness 2.5.
  - e_i = x_i + Σ_{n=3..8} E_n^hash(Hash(g_{i,n})), i.e. hashed byte n-gram embeddings added to byte embeddings.
  - 1B model on 100B bytes: Wikipedia bits-per-byte 0.892 (no n-gram) → 0.831 (400k-row tables for n = 3..8). Hashes are described as "vital".
- **SCONE (Yu et al., arXiv 2502.01637, 2025).** Contextualized frequent-n-gram ("f-gram") embeddings from a separate model, offloaded at inference. Beats a 1.9B baseline at half the inference FLOPs. — [arXiv 2502.01637](https://arxiv.org/pdf/2502.01637). Closeness 2.5.
- **LookupLM (Huang et al., arXiv 2104.04552, 2021).** An extra embedding table of the previous n-gram in an RNN LM, scaled to about 1B parameters. Long-tail log-perplexity −2.44 and long-tail WER −23.4%, comparable to 6.2× more FLOPs. — [arXiv 2104.04552](https://arxiv.org/abs/2104.04552). Closeness 2.5.
- **JTok (arXiv 2602.00800, 2026).** Token-indexed modulation vectors from auxiliary embedding tables, from 650M to 61B total parameters. Reduces validation loss, with power-law scaling of token-indexed parameters. JTok-M matches vanilla MoE quality with 35% less compute. — [arXiv 2602.00800](https://arxiv.org/abs/2602.00800). Closeness 2.
- **"Scaling Embeddings Outperforms Scaling Experts" (arXiv 2601.21204, 2026).** N-gram embedding branches added to token embeddings. LongCat-Flash-Lite (68.5B total, ~3B active, more than 30B parameters in embeddings). — [arXiv 2601.21204](https://arxiv.org/abs/2601.21204). Closeness 2.
- **Tao et al. (arXiv 2407.13623, 2024).** Scaling laws with vocabulary size: the optimal vocabulary grows with compute (e.g. Llama2-70B should have about 216K). — [arXiv 2407.13623](https://arxiv.org/abs/2407.13623). Closeness 1.

**Analogues in recommender systems**
- **Semantic IDs (Singh et al., RecSys 2024; arXiv 2306.08121).** Random hashed item IDs are replaced by RQ-VAE hierarchical cluster codes (with n-gram or SentencePiece hashing of code prefixes). Semantically related items share parameters. This improves generalization on new and long-tail items without hurting overall quality, on YouTube ranking. — [arXiv 2306.08121](https://arxiv.org/abs/2306.08121)
- **Meta follow-up (arXiv 2504.02137).** Semantic IDs give more stable embeddings than random hashing for low-impression items. — [arXiv 2504.02137](https://arxiv.org/pdf/2504.02137)
- Closeness 3.5 conceptually: "replace random collisions with semantic-cluster sharing" is exactly the idea's inductive bias, but in another domain.

### Inferences
- The idea can be framed as "semantic-partition compositional embedding" (QR/hash with Brown or k-means classes as the quotient). It is also a unigram, class-level member of the keyed-input-table family (N-Grammer, Over-Encoding, Engram, BLT). Reviewers will likely see it through these lenses.
- Over-Encoding's log-linear law and N-Grammer's results make "extra input lookups reduce loss" well established. A constant 1.24× effective-parameter multiplier from only K = 64–512 extra rows would be a notably cheap point on that curve. The closest test would be a comparison against a hashed-bigram or prefix-hash table of equal size, and against a random-partition (QR-style) control with the same K.
- **Frequency profile contrast.**
  - Leviathan (index-based sharing) and FRAGE / AGG / Syntactic Smoothing (see Q4) all find gains concentrated in rare tokens.
  - The idea's reported uniform relative gain across frequency departs from that pattern, and would be a distinguishing empirical claim if it holds at scale.
  - That uniformity is more consistent with the benefit coming from the multi-token "prefix" (n-gram-like) component than from rare-word sharing. This is an inference that needs an ablation: classes only on single-token words vs. only on continuation pieces.

### Gaps
- Result numbers for KD codes, Shu & Nakayama and hash embeddings on LM perplexity were not extracted.
- Cluster-CBOW's Table 6 and 8 LM perplexities were not retrievable (ACL Anthology blocked).
- No paper was found that ran QR or hash embeddings with semantic (Brown or k-means) partitions in LM pretraining. This absence is notable but may reflect search limits.

---

## Q4. Rare-word handling in pretraining: FRAGE, Mimick / attentive mimicking, representation degeneration, frequency effects on LM loss, rare-token gradients

### Takeaway
Rare-token embeddings are known to be poorly trained and to degrade the whole embedding geometry. The cause is a combination of weight tying, rare-token gradient components, and heavy-tailed class imbalance that slows optimization for rare classes. Fixes include:
- adversarial frequency-agnostic training;
- gradient gating;
- class-aware label smoothing;
- form-and-context "mimicking" (built post hoc).

Several of these use coarse class information (POS) on the output or loss side, not at the input. Their gains are typically concentrated on rare tokens.

### Cited Findings
- **FRAGE (Gong et al., NeurIPS 2018; arXiv 1809.06858).** Read: [arXiv 1809.06858](https://arxiv.org/pdf/1809.06858). Closeness 2.
  - A discriminator separates popular from rare word embeddings, and adversarial training makes the embeddings frequency-agnostic.
  - More than 85% of rare words have rare words as nearest neighbours.
  - Test-perplexity improvements across checkpoints:

    | Baseline | PTB | WT2 |
    |---|---|---|
    | AWD-LSTM | 0.8 / 1.2 / 1.0 | 2.3 / 2.4 / 2.7 |
    | AWD-LSTM-MoS | 0.76 / 1.13 / 1.15 | 1.15 / 1.72 / 1.54 |

  - Larger gains on WT2, "which contains more rare words".
  - MT: +1.06 / +0.71 BLEU (WMT14 En-De / IWSLT14 De-En).
- **Gao et al. (ICLR 2019; arXiv 1907.12009), "Representation Degeneration Problem".** With likelihood training and weight tying, embeddings degenerate into a narrow cone. A cosine regularizer gives +1.08 / +0.93 BLEU on WMT14 En-De / De-En. A 2020 Findings paper argues cosine regularization is insufficient and proposes Laplacian regularization. — [arXiv 1907.12009](https://www.arxiv.org/abs/1907.12009); [Findings EMNLP 2020.46](https://aclanthology.org/2020.findings-emnlp.46.pdf). Closeness 1.5.
- **Yu et al. (ACL 2022; arXiv 2109.03127), "Rare Tokens Degenerate All Tokens".** The rare-token-specific gradient component drives degeneration for all tokens. Adaptive Gradient Gating (AGG), with dynamic rare-token grouping per step, improves LM (especially medium and rare frequency groups), word similarity and MT. — [arXiv 2109.03127](https://arxiv.org/abs/2109.03127v2). Closeness 1.5.
- **Syntactic Smoothing (Goriely, Diehl Martinez, Caines, Buttery & Beinborn, 2024; arXiv 2410.11462).** Read: [arXiv 2410.11462](https://arxiv.org/pdf/2410.11462). Closeness 2.5: class (POS) information shared across tokens to help rare ones, on the loss side.
  - Introduces a frequency-bias metric (sentence perplexity vs. token frequency on BLiMP).
  - Proposes label smoothing that spreads target probability to syntactically similar tokens, where similarity comes from POS-tag distributions. This is a class prior on the loss side.
  - Improves infrequent-token performance and reduces anisotropy in small BabyLM-scale pretraining.
  - Finds OPT-125M, RoBERTa-base and T5-base all exhibit frequency bias.
- **Mimick (Pinter, Guthrie & Eisenstein, EMNLP 2017; arXiv 1707.06961).** A character RNN mimics pretrained embeddings to produce OOV-word vectors. — [arXiv 1707.06961](https://arxiv.org/abs/1707.06961). Closeness 1.
- **Attentive Mimicking (Schick & Schütze, NAACL 2019; arXiv 1904.01617).** Form + attended informative contexts. — [arXiv 1904.01617](https://arxiv.org/pdf/1904.01617). Closeness 1.
- **"Rare Words: A Major Problem for Contextualized Embeddings…" (Schick & Schütze, AAAI 2020; arXiv 1904.06707).** BERT struggles with rare words. Attentive mimicking plus one-token approximation fixes them. — [arXiv 1904.06707](https://arxiv.org/pdf/1904.06707); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/6403). Closeness 1.
- **BERTRAM (Schick & Schütze, ACL 2020; arXiv 1910.07181).** Up to +25% absolute over BERT on rarified AG's News, MNLI and DBPedia, and state of the art on WNLaMPro. — [arXiv 1910.07181](https://arxiv.org/abs/1910.07181v3). Closeness 1.
- **Kunstner et al. (NeurIPS 2024; arXiv 2402.19449), "Heavy-Tailed Class Imbalance and Why Adam Outperforms GD on LMs".** Under GD, the loss of infrequent tokens decreases much more slowly than for frequent ones. Adam and sign-based methods are less sensitive. Shown on linear models and LMs. A 2025 follow-up (arXiv 2506.12543) finds the Adam–SGD gap appears in large-batch but not small-batch regimes. — [arXiv 2402.19449](https://arxiv.org/abs/2402.19449v1); [arXiv 2506.12543](https://arxiv.org/pdf/2506.12543). Closeness 1.5: a mechanistic reason why sharing gradient through class embeddings could speed rare-token learning.
- **Chang & Bergen (TACL 2022; arXiv 2110.02406).** LM word acquisition depends far more on frequency than children's does. Predictions track unigram, then bigram statistics early in training. — [arXiv 2110.02406](https://arxiv.org/abs/2110.02406). Closeness 1.
- **Kandpal et al. (arXiv 2211.08411).** LLMs struggle to learn long-tail knowledge. — [arXiv 2211.08411](https://arxiv.org/abs/2211.08411). Closeness 1.
- **Land & Bartolo (arXiv 2405.05417), "Fishing for Magikarp".** Under-trained tokens exist in released LLMs. — [arXiv 2405.05417](https://arxiv.org/abs/2405.05417). Closeness 1.
- **Weight tying (Press & Wolf, arXiv 1608.05859; Inan et al., arXiv 1611.01462)** is the default setup under which degeneration is studied. — [arXiv 1608.05859](https://arxiv.org/abs/1608.05859); [arXiv 1611.01462](https://arxiv.org/abs/1611.01462). Closeness 1.
- **SenseBERT (above)** motivates its supersense input term explicitly by rare words. — [arXiv 1908.05646](https://arxiv.org/pdf/1908.05646)
- **Leviathan (above)** finds input-side sharing helps the rarest tokens most (−81% perplexity), near zero for frequent ones. — [arXiv 2601.22040](https://arxiv.org/pdf/2601.22040)

### Inferences
- The rare-word literature predicts that class or shared input embeddings should help rare tokens disproportionately, via shared gradient (Kunstner, Leviathan, SenseBERT's rationale). The idea's finding of roughly uniform relative gain across frequency therefore goes against this prior. It is either a novel and interesting result, or a sign that the gain comes mainly from the causal-prefix (context) component rather than from type-level sharing. This should be resolved by ablation.
- If the gain partly comes from faster rare-token learning, it might shrink with longer training or with Adam tuning (per Kunstner). Tracking the multiplier vs. training tokens, not just vs. parameters, would address this.

### Gaps
- I found no paper reporting per-frequency-bin LM loss for an additive class or feature input embedding in transformer pretraining. LIME reports per-token accuracy shifts (suffixes, digits, entities) but not frequency bins.

---

## Q5. Has anyone published that adding a cluster-code embedding to token embeddings improves LM pretraining loss or scaling? (closest matches and verdict)

### Takeaway
I found no published paper (through Dec 2026, to the extent searchable) showing that an unsupervised word-cluster-ID embedding added to token embeddings improves transformer LM pretraining loss or scaling, let alone one reporting a constant effective-parameter multiplier.
- **Closest in mechanism and setting:** LIME (Dec 2025), with supervised POS/NER tags, non-causal, and gains mostly vanishing under causal evaluation.
- **Closest with clusters:** N-Grammer (2022), with online PQ clusters, but as bigram keys, concatenated, not a unigram class term.
- **Older precedents:** the additive or concatenated factor mechanism itself (FNLM 2006, Botha & Blunsom 2014, Sennrich & Haddow 2016, SenseBERT 2019), including Brown clusters as LM factors (Adel et al. 2013–2015).

### Cited Findings
**Five closest matches, ranked**
1. **LIME, arXiv 2512.07522 (2025).** Closeness 4.5.
   - What matches: additive (summed) class embeddings (POS 51, NER 20) into token embeddings of decoder-only LMs during pretraining (500M–2B, 302B tokens). It reports perplexity, accuracy and token-efficiency gains (e.g. 500M perplexity 19.72 → 18.50).
   - How it differs: supervised spaCy tags, not clusters; word tags copied to all subwords; non-causal tagging. Strictly causal evaluation shrinks gains to +0.18 / +0.05 / +0.05 pp accuracy. Relative gains shrink with size; no constant multiplier.
   - Source: [arXiv 2512.07522](https://arxiv.org/abs/2512.07522)
2. **SenseBERT, arXiv 1908.05646 (2019/2020).** Closeness 4.
   - What matches: input = (W + S M)x + p, i.e. supersense-class embeddings summed into token embeddings during pretraining, explicitly to help rare words.
   - How it differs: supervised WordNet lexicon, BERT MLM, a word can have several classes, and it is coupled to a supersense-prediction loss. No isolated LM-loss ablation of the input term.
   - Source: [arXiv 1908.05646](https://arxiv.org/pdf/1908.05646)
3. **N-Grammer, arXiv 2207.06366 (2022).** Closeness 3.5.
   - What matches: learned token cluster IDs (PQ, 4K–8K clusters) drive extra input embeddings in causal LM pretraining on C4, with perplexity gains (234M: 15.32 → about 14.79 with a 343M-parameter N-Grammer, matching a 284M dense model).
   - How it differs: bigrams of cluster IDs (not unigram classes), concatenated, online clusters over contextual embeddings, much larger K and tables.
   - Source: [arXiv 2207.06366](https://arxiv.org/pdf/2207.06366)
4. **Factored NLMs (Alexandrescu & Kirchhoff 2006) and the factored RNNLM line (Shi et al. 2012; Wu et al. 2012; Adel et al. 2013–2015 with Brown clusters).** Closeness 3.5.
   - What matches: the same idea (word + factor or class embeddings at the NLM input), including Brown clusters as factors, with perplexity gains in sparse-data settings.
   - How it differs: pre-transformer, word-level vocabularies, small data, no scaling analysis.
   - Sources: [N06-2001](https://aclanthology.org/N06-2001/); [arXiv 1710.01809](https://arxiv.org/abs/1710.01809); [Interspeech 2012](https://www.isca-archive.org/interspeech_2012/shi12_interspeech.html)
5. **Sennrich & Haddow 2016 / Factored Transformer 2021.** Closeness 3.
   - What matches: POS, morphological and lemma feature embeddings combined with subword embeddings; word features copied to every subword.
   - How it differs: encoder side in NMT, BLEU gains, not LM pretraining.
   - Sources: [arXiv 1606.02892](https://arxiv.org/pdf/1606.02892); [arXiv 2004.08053](https://arxiv.org/abs/2004.08053v2)
   - Honourable mentions (closeness 3–3.5): Engram's surjective tokenizer canonicalization before n-gram lookup ([arXiv 2601.07372](https://arxiv.org/html/2601.07372v1)); Over-Encoding's n-gram input tables with a log-linear law ([arXiv 2501.16975](https://arxiv.org/html/2501.16975v2)); Botha & Blunsom's additive morpheme + surface-form embeddings ([PMLR](https://proceedings.mlr.press/v32/botha14.html)); Semantic IDs in recommender systems ([arXiv 2306.08121](https://arxiv.org/abs/2306.08121)).

**Explicit answer to "does any paper publish that a cluster-code input embedding improves LM pretraining loss?"**
- Not with unsupervised word clusters summed at the input of a transformer LM. No such paper was found.
- The nearest published loss improvements come from:
  - supervised tag embeddings (LIME; confounded by tagger lookahead);
  - learned cluster-ID bigram tables (N-Grammer);
  - hashed or compressed n-gram tables (Over-Encoding, Engram, BLT).

**Search coverage**
- Web searches (standard and extended) and arXiv API queries covered: "cluster embedding", "class embedding", "word class", "word clusters", "Brown clusters" + {neural LM, BERT, transformer, pretraining}, "factored" + LM, "linguistic features" + pretraining, "part-of-speech embeddings", "coarse-grained token embedding", "type-level lexical features", "hierarchical token IDs / semantic IDs", "k-means cluster ID" + GPT, and "frequency-aware embedding sharing".
- None surfaced a closeness-5 match.

### Inferences
**Novelty assessment**
- *Not novel:* the generic mechanism "token embedding + class or factor embedding", including Brown clusters as LM factors.
- *Plausibly novel, if confirmed:*
  - (a) applying unsupervised whole-word clusters (K = 64–512) additively in causal transformer pretraining with BPE;
  - (b) the strictly causal prefix-word class assignment for multi-token words, which fixes the leakage that LIME's and Sennrich's word-to-all-subwords alignment introduces;
  - (c) characterizing the benefit as a scale-invariant effective-parameter multiplier (about 1.24×). LIME reports shrinking relative gains with size, and Over-Encoding a log-linear law in table size;
  - (d) a frequency-uniform gain profile, which contrasts with rare-token-concentrated gains in Leviathan, FRAGE and AGG.

**Expected reviewer objections and controls**
- (i) **Random-partition control.** Is the gain from semantics or just from an extra shared table? Compare against a random partition with the same K (QR or hash style).
- (ii) **Hashed prefix or n-gram control.** For multi-token words, is the gain just n-gram information? Compare against a hashed prefix or bigram table of equal size (Over-Encoding, Engram).
- (iii) **Scale.** Does the multiplier survive above 6.6M parameters? LIME's relative gains shrink from 500M to 2B, and its causal gains are tiny at 1B–2B.
- (iv) **Cluster leakage.** Were the clusters built on held-out data or on the training corpus? Brown clustering uses bigram statistics, which inject corpus n-gram information; this is legitimate but should be stated.

### Gaps
- Citation-chain traversal (papers citing LIME, N-Grammer, SenseBERT or Sennrich & Haddow) could not be done because Semantic Scholar was blocked. A small 2026 workshop paper or thesis could exist that these searches missed. The KTH POS-embedding thesis is an example of the kind of work that is easy to miss.
- The full text of Feng's 2023 thesis ("Improving Word Representations for Language Modeling"), which reportedly uses word clusters in character-aware NLMs, could not be read (host blocked). It may contain input-side cluster experiments relevant to the idea.
