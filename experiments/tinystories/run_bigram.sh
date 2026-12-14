#!/bin/bash
# variance-dominated regime: hashed word-bigram table (2^18 rows) with / without a class-bigram prior.
# Waits for the overnight queue (pid 2417791), smoke-tests the new arms, then S1/S4 first, S16 last; 2 workers.
cd "$(dirname "$0")"
while kill -0 2417791 2>/dev/null; do sleep 30; done
export BPEDATA=data/bpe_prep512.npz
for a in inbhc-bwd4 inbc; do
  MAX_STEPS=300 taskset -c 2-15 "$HOME/venvs/rocm/bin/python" bpe_train.py $a 64 0 1 /tmp/bigram_smoke || { echo "smoke test $a failed"; exit 1; }
done
rm -rf /tmp/bigram_smoke
export OUT=runs_bpe512
ARMS=inbh,inbhc,inbc,inbh-bwd4,inbhc-bwd4 DS=128,64 SS=1,4 SEEDS=0,1,2 bash run_bpe_local.sh 2
ARMS=inbh,inbhc,inbc,inbh-bwd4,inbhc-bwd4 DS=128,64 SS=16 SEEDS=0,1,2 bash run_bpe_local.sh 2
echo "$(date) bigram queue finished"
