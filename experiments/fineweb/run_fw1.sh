#!/bin/bash
# FineWeb first pass: waits for the TinyStories bigram queue (pid 2466752), smoke test, then seed 0 of 7 arms on
# 100M tokens (d384, 6 layers), 1 worker (the 50k-vocab logits need ~2-3 GB per process)
cd "$(dirname "$0")"
while kill -0 2466752 2>/dev/null; do sleep 30; done
PY=$HOME/venvs/rocm/bin/python
unset HSA_OVERRIDE_GFX_VERSION
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FWDATA=data FWPREP=data/fw_prep_K256.npz
MAX_STEPS=40 EVERY=20 taskset -c 2-15 $PY fw_train.py bhc-bwd1 384 6 0 1e8 /tmp/fw_smoke || { echo "smoke test failed"; exit 1; }
rm -rf /tmp/fw_smoke
ARMS=plain,bhc-bwd1,bh-bwd1,bh,bhc,tc,bc DS=384 LS=6 SEEDS=0 DTOKS=1e8 taskset -c 2-15 $PY fw_train.py grid runs_fw
echo "$(date) fw first pass finished"
