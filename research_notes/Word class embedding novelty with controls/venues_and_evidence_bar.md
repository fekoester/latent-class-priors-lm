# Venues and evidence bar for a small-scale word-class-embedding LM finding (as of 13 Dec 2026)

Scope: where a toy-scale result can be published (2-layer transformers, 46k-6.6M params, TinyStories; about 1.24x effective-parameter multiplier; permuted-class and train-split-only controls; planned GPT-2-124M modded-nanogpt test and possibly BabyLM Strict-Small), and what evidence comparable accepted papers showed.

Access note: iclr.cc, blog.iclr.cc, openreview.net and jmlr.org could not be fetched from this session (DNS blocked by the network allowlist). Facts from those hosts come from search-engine snippets of the official pages and are marked "(snippet)". No OpenReview review text could be read directly.

## Q1. Venues: scope, tracks and 2026-2027 deadlines

### Takeaway
All 2026 deadlines for the natural venues have passed: BabyLM 2026 (direct submissions mid-July 2026), TokShop@COLM 2026 (23 June 2026) and the ICLR 2027 blogpost track (1 Dec 2026). The open or upcoming options are:
- ICLR 2027 workshops (suggested contribution deadline about 1 Feb 2027);
- ACL 2027 via ARR (4 Jan 2027);
- TMLR (rolling);
- COLM 2027 (likely late March 2027, an estimate);
- BabyLM 2027 (likely mid-July 2027, an estimate; not yet announced).

BabyLM and the tokenization or efficiency workshops explicitly welcome small-scale architecture work. TMLR's criteria (claims supported by evidence, plus interest to some readers) also suit a carefully controlled small-scale study.

### Cited Findings

**BabyLM 2026 (verified, from the official CfP on arXiv)**
- The 2026 BabyLM workshop is the 2nd BabyLM Workshop, co-located with EMNLP 2026 in Budapest, 24–29 Oct 2026 (exact date TBA in the CfP; the ACL portal lists 28 Oct 2026). [arXiv CfP 2602.20092v2](https://arxiv.org/html/2602.20092v2); [ACL portal listing](https://www.aclweb.org/portal/content/2nd-babylm-workshop)
- Tracks: STRICT (≤100M words), STRICT-SMALL (≤10M words), and a new MULTILINGUAL track (English/Dutch/Chinese, 100M tokens adjusted by Byte Premium). The Multimodal and Interaction tracks were folded into Strict/Strict-small. [arXiv CfP](https://arxiv.org/html/2602.20092v2)
- Exposure cap: a model is evaluated "after at most 100M words for the Strict-small track and after at most 1B words for all other tracks", counting repeated exposures. This means about 10 epochs on the standard corpora. Generated tokens and text from external models count toward the limit. [arXiv CfP](https://arxiv.org/html/2602.20092v2)
- Compute is explicitly unrestricted ("We have _not_ chosen to restrict the amount of compute"), and there is no explicit model-size limit. [arXiv CfP](https://arxiv.org/html/2602.20092v2)
- Required checkpoints: every 1M words up to 10M, every 10M up to 100M, then every 100M up to 1B (the last step is not required for Strict-small). [arXiv CfP](https://arxiv.org/html/2602.20092v2)
- Evaluation is mostly zero-shot probability comparisons (building on the 2025 pipeline), plus hidden tasks released shortly before the deadline. Baselines for Strict/Strict-small are GPT-BERT, a SimPO-based preference-optimization baseline and GPT-2 Small. [arXiv CfP](https://arxiv.org/html/2602.20092v2)
- Competition entries need a paper (submitted via OpenReview), a Hugging Face model with intermediate checkpoints, predictions uploaded to the HF leaderboard, and a datasheet for any custom data. [arXiv CfP](https://arxiv.org/html/2602.20092v2)
- Workshop-paper track:
  - up to 8 pages, archival or (on request) non-archival, double-blind, EMNLP workshop format;
  - workshop papers need not enter the competition;
  - "Data-efficient architectures and training techniques" are listed in scope.
  [arXiv CfP](https://arxiv.org/html/2602.20092v2); [ACL portal](https://www.aclweb.org/portal/content/2nd-babylm-workshop)
- 2026 timeline (tentative in the CfP):
  - mid-Feb: CfP and data released;
  - early April: evaluation pipeline and baselines released;
  - 25 May: ARR submission deadline;
  - mid-July: direct-submission deadline (ACL portal gives 15 July 2026);
  - early August: reviews due and ARR commitment;
  - mid-August: decisions;
  - early September: camera-ready.
  [arXiv CfP](https://arxiv.org/html/2602.20092v2); [ACL portal](https://www.aclweb.org/portal/content/2nd-babylm-workshop)
- Precedent on word classes in BabyLM: the 2023 CLIMB paper used word classes for curriculum learning. Because the strict-small rules barred supervised POS taggers, it clustered words with an *unsupervised* tagger and mapped the clusters to UPOS. [CLIMB, arXiv 2311.08886](https://arxiv.org/pdf/2311.08886) (via search snippet)
- Related 2025 BabyLM entries that change input embeddings:
  - Edman et al. combine POS-informed masking with n-hot character-level input embeddings (Strict-small). [arXiv 2510.20475](https://www.arxiv.org/pdf/2510.20475)
  - Kumar, Lango and Dušek initialise token embeddings from FastText vectors trained on the same corpus. [2025.babylm-main.37](https://preview.aclanthology.org/ingest-emnlp/2025.babylm-main.37.pdf)
  - Bölücü and Can use morpheme tokenization at 10M and 100M words. [2025.babylm-main.21](https://preview.aclanthology.org/vol-to-evt/2025.babylm-main.21.pdf)
  - These details come from search snippets only; the full papers were not read.
- A separate Chinese BabyLM Challenge ran at NLPCC 2026 (model deadline 11 June 2026). [ACL portal](https://www.aclweb.org/portal/node/14493)

**BabyLM 2027 (not announced)**
- No 2027 call was found. (Inference/estimate: if the 2026 pattern repeats, expect a CfP around Feb 2027, an ARR route around May 2027, and direct submissions around mid-July 2027, co-located with EMNLP 2027 or another fall *ACL event.)

**Tokenization Workshop (TokShop)**
- The 2nd TokShop was held at COLM 2026: submissions closed 23 June 2026 (AoE), notification 24 July 2026, workshop 9 Oct 2026 in San Francisco. Papers are **non-archival**, either research papers (up to 9 pages) or extended abstracts (up to 2 pages); review is double-blind via OpenReview and arXiv preprints are allowed. [ACL portal TokShop@COLM 2026](https://www.aclweb.org/portal/content/tokenization-workshop-colm-2026); [tokenization-workshop.github.io](https://tokenization-workshop.github.io/)
- Topics include subword methods, byte/pixel/patch inputs and statistical analysis of token distributions. The 1st edition was at ICML 2025 (18 July 2025). [tokenization-workshop.github.io](https://tokenization-workshop.github.io/); [ICML 2025 workshop page](https://icml.cc/virtual/2025/workshop/39998)
- No 2027 edition was found (estimate: if it repeats, a deadline around May–June 2027).

**ICLR 2027 (snippets of iclr.cc, which could not be fetched)**
- Workshops: "Suggested Submission Deadline for Workshop Contributions: 1 Feb 2027"; "Mandatory Accepted Paper Notification Date: 26 February 2027". The page also says workshops are on "April 29 and 30, 2026", apparently a typo for 2027. [ICLR 2027 Call for Workshops (snippet)](https://iclr.cc/Conferences/2027/CallForWorkshops)
- The accepted ICLR 2027 workshop list was not found. For scale, ICLR 2026 accepted 40 of 135 workshop proposals. [ICLR blog (snippet)](https://blog.iclr.cc/2026/01/13/iclr2026-workshops/)
- ICLR 2027 blogpost track: deadline 1 Dec 2026, 23:59 AoE (already passed); notification 1 Mar 2027. [ICLR 2027 Call for Blog Posts (snippet)](https://iclr.cc/Conferences/2027/CallForBlogPosts)
- ICLR 2027 main-track deadline (already passed): official pages disagree, with 25 Sep 2026 on the Dates page and CfP versus 16 Sep 2026 in the Author Guidelines. [Dates (snippet)](https://www.iclr.cc/Conferences/2027/Dates); [Author Guidelines (snippet)](https://iclr.cc/Conferences/2027/AuthorGuidelines)

**NeurIPS workshops (ENLSP and others)**
- NeurIPS 2026 workshops: proposal deadline 6 June 2026, suggested contribution deadline 29 Aug 2026, workshops 11–13 Dec 2026 (multi-site). All are now past. [NeurIPS 2026 Call for Workshops (snippet)](https://neurips.cc/Conferences/2026/CallForWorkshops)
- ENLSP ran at NeurIPS 2022–2024. Its 2024 scope covered efficiency of language and foundation models in architecture, training and inference; the 2024 submission deadline was 30 Aug 2024. No 2026 or 2027 ENLSP call was found. [ENLSP 2024 CfP](https://mailman.srv.cs.cmu.edu/pipermail/connectionists/2024-August/041881.html)
- Estimate: NeurIPS 2027 workshop contribution deadlines will fall around late August to September 2027.

**ACL Rolling Review / *ACL (ACL/EMNLP Findings route)**
- ACL 2027 (Kyoto, 17–22 Aug 2027): ARR submission deadline 4 Jan 2027; commitment date TBD. [ACL 2027 First CfP](https://www.aclweb.org/portal/node/14606); [ARR dates](https://aclrollingreview.org/dates); [LINGUIST List](https://linguistlist.org/issues/37/3233/)
- The EACL 2027 cycle (Aug 2026) and NAACL/COLING 2027 cycle (12 Oct 2026) have closed. [NAACL 2027 CfP](https://groups.google.com/g/ml-news/c/gGeNM3cn3nU); [EACL 2027 CfP](https://list.sigdial.org/empathy/thread/YNIY2PMTVPIMI7STVLNHB7C4BRFNXKSI)
- No EMNLP 2027 dates were found. (Estimate based on the 2026 pattern, where BabyLM used the 25 May ARR deadline: a May 2027 ARR cycle.)
- Findings acceptance is decided within the same ARR review; there is no separate deadline (inference from how ARR works).

**COLM 2027**
- Not announced. COLM 2026 had an abstract deadline of 26 Mar 2026, a full-paper deadline of 31 Mar 2026, and the conference on 6–9 Oct 2026 in San Francisco. [COLM announcements](https://groups.google.com/g/colm-announcements/c/2oPngEGMeMc); [mldeadlines COLM](https://mldeadlines.com/conference/colm/)
- Estimate: late March 2027 for COLM 2027.

**TMLR (rolling submission)**
- Criterion 1: "Are the claims made in the submission supported by accurate, convincing and clear evidence?" The reviewer guide calls this the most important criterion.
- Criterion 2: whether "at least some individuals in TMLR's audience would be interested."
- Reviewers who are unsure whether a criterion is met should assume it is. Gaps between claims and evidence can be closed by adding experiments *or by reducing claims*.
- Sources: [TMLR Acceptance Criteria (snippet)](https://www.jmlr.org/tmlr/acceptance-criteria.html); [TMLR reviewer guide (snippet)](https://jmlr.org/tmlr/reviewer-guide.html); [TMLR editorial policies (snippet)](https://www.jmlr.org/tmlr/editorial-policies.html)

### Inferences
- **Best fit now: TMLR.** It is rolling and judges claims against evidence, not novelty or scale. That suits a narrowly scoped claim, for example: "a distributional word-class embedding gives a ~1.24x effective-parameter multiplier over 46k–6.6M params on TinyStories, and the gain vanishes under class permutation." The paper should state the scale limit explicitly.
- **Fastest feedback: an ICLR 2027 workshop** (about 1 Feb 2027), as a 4-page workshop paper with the toy-scale sweep plus the controls.
  - Which ICLR 2027 workshops exist (tokenization, efficient pretraining, scaling, science of DL) could not be verified because the list was not accessible or not yet published. Check iclr.cc in late Dec 2026 / Jan 2027.
- **BabyLM 2027** (estimated mid-July 2027) is the most natural home if the method is run under Strict-Small rules:
  - the word classes must be induced only from the 10M-word training data, as the user's train-split-only control already does;
  - the CLIMB precedent suggests unsupervised clustering is acceptable while supervised taggers were not in 2023;
  - check the 2027 rules when they are released.
  - BabyLM also takes non-competition workshop papers, so the toy-scale + 124M results could go there without a leaderboard entry.
- **TokShop:** non-archival (a 2027 edition is unconfirmed), so it does not preclude a later archival venue. Its scope (input representations, token statistics) fits an "extra input embedding from word classes" paper well.
- **ACL 2027 via ARR (4 Jan 2027):** probably too soon to include the 124M run, given about 30 h per run on the user's GPU and the need for multiple seeds.

### Gaps
- BabyLM 2027 dates, tracks and rules are not announced.
- The ICLR 2027 accepted-workshop list could not be retrieved (iclr.cc and blog.iclr.cc blocked; possibly not yet published).
- No 2027 TokShop, ENLSP, WANT or scaling-law workshop calls were found. No evidence was found of a WANT workshop after 2024.
- COLM 2027 and EMNLP 2027 dates are not announced.

## Q2. Evidence bar in comparable accepted or preprint papers (scale, seeds, baselines, controls, compute)

### Takeaway
Embedding-augmentation papers at main venues (Over-Tokenized at ICML 2025; Scaling Laws with Vocabulary at NeurIPS 2024) trained models from hundreds of millions to billions of parameters. LIME (500M–2B) is still an arXiv preprint with no venue found.

The strongest precedent for the user's *toy-scale* framing is arXiv 2511.21622, accepted at NeurIPS 2026, which ran ablations on tiny Transformers (1.6M–29M) and reported "compute-equivalent gain" multipliers. It also argues that such gains are scale-dependent, which is the key reviewer concern.

Optimizer papers built on modded-nanogpt (NorMuon at ICML 2026; Polar Express at ICLR 2026) used 124M–774M GPT-2 models, 1–10B tokens and 4–8 datacenter GPUs. They reported single runs with learning-rate sweeps, with no seed counts or significance tests. The speedrun's own record rule (p<0.01 over multiple runs) is stricter than these papers.

### Cited Findings

**Toy-scale precedent with an effective-compute multiplier**
- arXiv 2511.21622, "On the Origin of Algorithmic Progress in AI: Evidence from Language Model Pre-Training" (Gundlach, Fogelson, Lynch, Trisovic, Rosenfeld, Sandhu, Thompson), is accepted at NeurIPS 2026 (camera-ready v2, 10 Nov 2026). It measures algorithmic gains as compute-equivalent gain (CEG) multipliers from ablations at small compute. [arXiv abs 2511.21622](https://arxiv.org/abs/2511.21622)
  - Note: this ID is not a "3.6M-param architecture ablation" paper as the brief suggested; the brief's description may conflate it with another paper.
- Its method and findings:
  - ablations on "a small Transformer baseline" with batch size 64, varying one component at a time;
  - CEG = the compute needed to reach a fixed validation threshold;
  - scaling runs on Transformers of about 1.6M–29M params and LSTMs of about 1.6M–20.5M params, on C4 with the GPT-2 tokenizer;
  - combined gains are sub-multiplicative (7.9x measured vs 21.7x predicted);
  - key claim: "Improvements in neural network architecture are not scale invariant", and "Scale-dependent innovations may appear modest at small scales";
  - compute: MIT SuperCloud and Lincoln Lab HPC; seed counts were not found in the portion read.
  [arXiv HTML 2511.21622v2](https://arxiv.org/html/2511.21622v2)
- "Small-Scale Experiments: Are We There Yet?" (Lourie, Cho, Ullrich, Lotfi, arXiv 2608.11859, Aug/Oct 2026, no venue listed) argues that small-scale scaling experiments (from about 4M params) are unreliable mainly because of hyperparameters. Small models are highly hyperparameter-sensitive, so scaling laws should be fitted on the *fully tuned* frontier. [arXiv 2608.11859](https://arxiv.org/abs/2608.11859)

**Embedding and n-gram augmentation papers**
- LIME (Sztwiertnia, Friedrich, Kersting, Schramowski, Deiseroth; arXiv 2512.07522, v1 8 Dec 2025):
  - linguistic-metadata (POS/NER-style) embeddings added to token embeddings in decoder LMs, at 500M–2B params;
  - "+0.01% parameters"; "adapts to the training distribution up to 56% faster";
  - **no venue listed, only v1**.
  [arXiv abs 2512.07522](https://arxiv.org/abs/2512.07522); [HF papers](https://huggingface.co/papers/2512.07522)
- Over-Tokenized Transformer (Huang et al.) is **ICML 2025** (PMLR 267:26261–26282). On OLMo2 with 400B training tokens, a 400M model with a 12.8M-entry n-gram input vocabulary (OE-12.8M) matches a 1B baseline. Loss falls log-linearly with input vocabulary size. [PMLR](https://proceedings.mlr.press/v267/huang25bb.html); [arXiv 2501.16975](https://arxiv.org/html/2501.16975v2)
- Scaling Laws with Vocabulary (Tao et al.) is **NeurIPS 2024**. It trains 33M–3B models on up to 500B characters (6 groups of non-vocabulary params from 33M to 1.13B, vocabulary from 4K to 96K at fixed FLOPs), validates at 3B with downstream evaluations, and uses three independent estimation methods. [arXiv 2407.13623](https://arxiv.org/abs/2407.13623v3); [NeurIPS poster](https://neurips.cc/virtual/2024/poster/93395)
- N-Grammer (Roy et al., Google, arXiv 2207.06366, 2022):
  - latent bigram IDs from product-quantized embeddings, evaluated on C4 language modelling and SuperGLUE, with Transformer and Primer baselines;
  - **no peer-reviewed venue found**; a listing tags it as an ARR Nov 2021 submission, which is unverified.
  [arXiv 2207.06366](https://arxiv.org/abs/2207.06366v1); [sotaverified listing](https://sotaverified.org/papers/n-grammer-augmenting-transformers-with-latent)
- DeepSeek Engram, "Conditional Memory via Scalable Lookup" (arXiv 2601.07372, Jan 2026):
  - hashed n-gram embedding memory with context-aware gating;
  - U-shaped allocation law between MoE and Engram parameters;
  - Engram-27B vs an iso-param/iso-FLOP MoE;
  - industrial scale and arXiv only (no venue confirmed).
  [arXiv 2601.07372](https://arxiv.org/html/2601.07372v1); [GitHub](https://github.com/deepseek-ai/Engram)

**Optimizer papers that use modded-nanogpt / GPT-2 FineWeb**
- NorMuon (Li, Liu, Liang, Chen, Zhao) is published at **ICML 2026** (PMLR 306). [PMLR](https://proceedings.mlr.press/v306/li26dh.html)
  - Setup: modded-nanogpt-style 124M and 350M GPT-2 on FineWeb, 3.2B and 4B tokens, compared only against Muon (Adam omitted as already shown in prior work), with a small β1 grid, on 8x A100-80GB.
  - Reporting: **no seed counts and no statistical tests**. Results are given as validation curves and "% fewer iterations to the same loss" (about 6% at 124M, about 15% at 350M). A 5.4B model is used for wall-clock.
  [arXiv HTML 2510.05491](https://arxiv.org/html/2510.05491)
- Polar Express (Amsel, Persson, Musco, Gower) is **ICLR 2026** (poster, with an oral page also listed). [ICLR 2026 poster (snippet)](https://iclr.cc/virtual/2026/poster/10006553)
  - Setup: "Following nano-gpt" (cites Modded-nanogpt); GPT-2-Small 124M and GPT-2-Large 774M on 1B FineWeb tokens, a subset extended to 10B tokens; 4x H100; learning-rate sweeps per method.
  - Reporting: **no seed counts or significance tests**.
  [arXiv HTML 2505.16932v4](https://arxiv.org/html/2505.16932v4)
- Turbo-Muon (arXiv 2512.04632) and Polar Switch (arXiv 2610.26742) also benchmark on the speedrun. [Turbo-Muon](https://arxiv.org/pdf/2512.04632); [Polar Switch](https://arxiv.org/pdf/2610.26742) (via search snippet; not read in full)

**modded-nanogpt itself**
- Record rules:
  - ≤3.28 *mean* val loss on FineWeb on 8x H100;
  - "submissions must provide enough run logs to attain a statistical significance level of p<0.01" (pure systems speedups exempt);
  - no changes to the data pipelines;
  - faster than the prior record on the same hardware.
  [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt)
- Record 62, "Bigram Hash Embedding", was added 19 Jan 2026. The current record (#92, 0.665 min, 30 Aug 2026) uses a "hashed bigram + trigram embedding table (84.6M rows)", plus value embeddings mixed into attention values. [README](https://github.com/KellerJordan/modded-nanogpt)
  - The "65B parameters" figure in the fetched summary looks wrong; verify on the page.
- Other tracks: Track 2 (GPT-2 Medium, target 2.92 val loss) and Track 3 (optimization, minimal *steps* at fixed architecture/data/batch, unlimited wall-clock). [README](https://github.com/KellerJordan/modded-nanogpt)
- The README lists no academic papers that cite the speedrun. [README](https://github.com/KellerJordan/modded-nanogpt)

**BabyLM findings (what has won)**
- 2025 (third challenge): winners were a diffusion LM, a mixture-of-experts model and an RL-based interactive approach. New objectives and architectures produced the best results, and training FLOPs did not fully correlate with performance. [Findings of the Third BabyLM Challenge, 2025.babylm-main.28](https://aclanthology.org/2025.babylm-main.28)
- 2023 (first challenge): over 30 submissions; LTG-BERT-based entries won; curriculum learning was "largely unsuccessful". [arXiv 2504.08165](https://arxiv.org/abs/2504.08165)
- No "best paper" award list was verified for 2024 or 2025.

### Inferences
- **The scale bar at main venues** for "add an embedding to the input" claims is ≥100M params and billions of tokens (Over-Tokenized, Scaling Laws with Vocabulary; LIME at 500M–2B is still unpublished as far as found).
  - A paper limited to ≤6.6M params on TinyStories would likely face "toy scale / does not transfer" objections at ICLR, NeurIPS or ICML main tracks.
  - 2511.21622 shows a NeurIPS paper *can* rest on 1.6M–29M-param ablations. Its contribution, however, was a measurement and methodology claim about scale-dependence, not a new architecture.
- **The planned 124M speedrun test is roughly at the bar** of accepted optimizer papers (NorMuon, Polar Express used 124M–774M), though their token budgets (1–10B) and hardware (4–8 H100/A100) exceed one RX 7800 XT.
  - One 124M run does not show that the multiplier holds over scale. A second size (for example the Track 2 / GPT-2-Medium recipe, or a smaller 30–60M point) would let the "constant multiplier" claim be tested beyond the toy regime.
- **Reporting rigor:** accepted optimizer papers did *not* report seeds or p-values; the speedrun's own p<0.01 rule is stricter.
  - Adopting the speedrun-style rule (multiple seeds per arm, a t-test on final val loss) would exceed the published bar and pre-empt "noise" criticism.
  - Given about 30 h per run, a plausible minimum is 3 seeds per arm (about 180 h for baseline vs treatment). This is an inference, not a cited norm.
- **The baseline matters most:** the current speedrun already contains a hashed bigram+trigram table (since record 62).
  - The key comparison is word-class embedding vs (or on top of) the existing hashed n-gram embedding at equal parameters.
  - The permuted-class control (same parameters, gain vanishes) is the kind of ablation that separates "information" from "capacity". None of the optimizer papers reviewed needed such a control, but embedding papers will be compared against N-grammer, Over-Tokenized and Engram-style hashed n-gram tables.
- **Hyperparameter tuning per scale** (per Lourie et al. 2608.11859): an effective-parameter multiplier measured at 46k–6.6M params is credible only if baseline and treatment are both tuned at each size. Reviewers familiar with this work may ask for LR sweeps per size.

### Gaps
- Seed counts and compute statements for 2511.21622 were not visible in the portion read (appendix truncated).
- Whether LIME has since been accepted anywhere is not established (arXiv v1 only, no comments field).
- N-Grammer's review history is unverified.
- No academic paper was found that reports p-values on modded-nanogpt; reporting there is mostly curves and step counts.

## Q3. What reviewers criticise in small-scale architecture papers

### Takeaway
No public OpenReview review text could be retrieved (openreview.net blocked here). The likely criticisms are therefore inferred from the evidence norms of accepted papers and from published caveats, notably scale dependence (2511.21622) and hyperparameter sensitivity at small scale (2608.11859). TMLR's criteria explicitly allow answering such critiques by narrowing claims instead of scaling up.

### Cited Findings
- "Scale-dependent innovations may appear modest at small scales," and architecture gains "are not scale invariant". This is a published argument that small-scale multipliers may not extrapolate in either direction. [arXiv 2511.21622v2](https://arxiv.org/html/2511.21622v2)
- Small models are highly hyperparameter-sensitive, and scaling laws hold on the tuned frontier, which most researchers do not reach. [arXiv 2608.11859](https://arxiv.org/abs/2608.11859)
- Architectural techniques effective in large models may not transfer to small-model regimes (and, by implication, vice versa). [arXiv 2512.20877 overview (snippet)](https://alphaxiv.org/overview/2512.20877v1)
- TMLR: if claims exceed evidence, reviewers may ask for more experiments, or authors may reduce their claims; unsure reviewers should assume the criteria are met. [TMLR Acceptance Criteria (snippet)](https://www.jmlr.org/tmlr/acceptance-criteria.html)
- The accepted embedding papers validated on downstream tasks in addition to loss:
  - Scaling Laws with Vocabulary: downstream at 3B;
  - N-Grammer: SuperGLUE;
  - LIME: reasoning and arithmetic accuracy.
  [arXiv 2407.13623](https://arxiv.org/abs/2407.13623v3); [arXiv 2207.06366](https://arxiv.org/abs/2207.06366v1); [arXiv 2512.07522](https://arxiv.org/abs/2512.07522)

### Inferences
Likely reviewer objections, and how the user's design answers each:
1. **"Toy scale / TinyStories is not real language."** Answer with the 124M FineWeb speedrun run and/or BabyLM Strict-Small (10M words of more naturalistic text).
2. **"Gain is just extra parameters."** This is already addressed by the permuted-class control at identical parameters. That is a strong control, and it should be the headline.
3. **"Leakage from class induction."** This is already addressed by computing classes from the training split only.
4. **"Missing strong baselines."** Expect requests to compare against hashed bigram embeddings (speedrun record 62 / N-grammer / Over-Tokenized / Engram), equal-parameter width increases, and possibly LIME-style supervised POS embeddings.
5. **"Seeds and noise."** Effects of a few percent in loss need multiple seeds and CIs. The speedrun p<0.01 convention is a ready-made standard.
6. **"Untuned baselines at small scale."** Tune the learning rate per size for both arms.
7. **"Only loss, no downstream evaluation."** For BabyLM, the zero-shot suite (BLiMP-style minimal pairs etc.) supplies this automatically. For FineWeb, HellaSwag-style zero-shot or similar is the norm in the cited papers.
8. **"Constant multiplier may not hold at scale."** Phrase it as "constant over 46k–6.6M" and treat the 124M point as an out-of-sample test, explicitly citing 2511.21622's scale-dependence argument.

### Gaps
- No OpenReview review text was read for any comparable paper (NorMuon, Polar Express, Over-Tokenized, BabyLM papers). openreview.net needs to be allowed in this session's network settings to retrieve actual reviewer quotes.
- No systematic study of reviewer criticisms of small-scale LM papers was found.
