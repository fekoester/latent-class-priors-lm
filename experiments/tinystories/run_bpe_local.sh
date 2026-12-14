#!/bin/bash
# BPE bridge sweep on a local GPU: N workers share the GPU (the model is tiny, so one process is launch-overhead
# bound; 4 concurrent processes give ~4x the throughput of one). Everything is resumable: rerun the same command
# after an interruption and it continues. Cores 0-1 are left free.
#   setsid nohup nice -n 19 bash tinystories/run_bpe_local.sh 4 > bpe.log 2>&1 < /dev/null &
# Measured on an RX 7800 XT (ROCm, torch 2.9 + rocm6.4, torch.compile without graphs): ~4 ms/step aggregate with
# 4 workers on an otherwise idle GPU; full grid (4 arms x d{64,128} x S{1,4,16} x 3 seeds = 72 runs, ~30k steps
# each) ~2.5 h. Do not share the GPU with other heavy ROCm jobs: a page fault plus MES firmware hang reset the GPU
# (and with it the desktop session) once when this ran next to another training job.
# Env: PY (python with torch), BPEDATA (from bpe_prep.py), OUT, ARMS, DS, SEEDS, PATIENCE.
cd "$(dirname "$0")"
N=${1:-4}
# default: a torch 2.13 + ROCm 7.1 venv (torch 2.9.1 + ROCm 6.4 gave GPU
# memory faults on this machine).
PY=${PY:-$HOME/venvs/rocm/bin/python}
unset HSA_OVERRIDE_GFX_VERSION
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export BPEDATA=${BPEDATA:-data/bpe_prep512.npz}
OUT=${OUT:-runs_bpe512}
# width sweep: at d>=256 the val gain per 3000 steps (~0.005 nats/piece) is below val noise, so patience 3000 stops
# runs at random (in_d512 stopped at 26.5k while leading plain at every checkpoint; plain ran to 56.5k).
[ "$OUT" = runs_width ] && export PATIENCE=${PATIENCE:-12000}
mkdir -p "$OUT/logs"
echo "$(date) start: $N workers, data $BPEDATA, out $OUT"
for i in $(seq 0 $((N - 1))); do
  taskset -c 2-15 "$PY" bpe_train.py grid "$OUT" "$i" "$N" >> "$OUT/logs/w$i.log" 2>&1 &
done
wait
echo "$(date) done: $(ls "$OUT"/res_*.json 2>/dev/null | wc -l) runs finished"
