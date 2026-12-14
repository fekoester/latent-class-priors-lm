# Run results

## `tinystories_bpe_runs.csv` (438 runs, BPE bridge on TinyStories)

| column | meaning |
|---|---|
| sweep | `runs_bpe512` (main grid and controls) or `runs_width` (width sweep d32-d512) |
| arm | model variant, as passed to `experiments/tinystories/bpe_train.py`, including modifiers (`-wdX`, `-drX`, `-rN`, `-LN`, `-bwdX`) |
| d | model width |
| layers | transformer layers (2 unless `-L4`) |
| S_Mwords | training words, millions (1, 4, 16) |
| seed | seed |
| params | total trainable parameters |
| test_nats_per_word | test NLL summed over a word's pieces, per word (the headline metric) |
| test_nats_per_piece | test NLL per BPE piece |
| best_val_nats_per_piece | best validation NLL (early-stopping point) |
| best_step / steps | step of the best checkpoint / steps run (patience 3000, max 60k) |
| table_wd, table_dropout, table_rank | regularisers of the exact prefix-word table, if any |
| bigram_wd, bigram_rows | weight decay and row count of the hashed bigram table, if any |

Arms: `plain`; `in` (class code of the prefix word, full-corpus classes); `aux` (class prediction as an auxiliary loss);
`both`; `inrand` (random classes, same K and sizes); `intrain` (classes from the training split only);
`inexact` (exact prefix-word table); `inexcls` / `inexclst` (exact table + class code, full-corpus / train-split classes);
`inbh` (exact table + hashed word-bigram table); `inbc` (exact table + class-bigram table); `inbhc` (both).

## `fineweb_runs.csv` (6 runs, FineWeb, GPT-2 tokens, 100M training tokens, seed 0)

Columns: arm, width, layers, training tokens, seed, params, validation NLL per token on 10M tokens, number of val tokens,
bigram-table decay and rows, wall-clock seconds. Then per-bucket counts (`_n`) and mean NLL (`_mean`), bucketed by the
training count of the input bigram (`by_bigram_*`) and of the target token (`by_target_*`).
