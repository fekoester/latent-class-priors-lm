#!/bin/bash
# FineWeb controls for the class-bigram table: random classes (same sizes and parameters) and a hash table with as
# many parameters as H + B. Waits for the first pass (pid 2512277). Seed 0, 100M tokens, d384, 6 layers.
cd "$(dirname "$0")"
while kill -0 2512277 2>/dev/null; do sleep 30; done
PY=$HOME/venvs/rocm/bin/python
unset HSA_OVERRIDE_GFX_VERSION
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FWDATA=data FWPREP=data/fw_prep_K256.npz
ARMS=bhr,bhr-bwd1,bh-rows317569 DS=384 LS=6 SEEDS=0 DTOKS=1e8 taskset -c 2-15 $PY fw_train.py grid runs_fw
echo "$(date) fw controls finished"
