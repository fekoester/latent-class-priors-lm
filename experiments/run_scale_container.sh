#!/usr/bin/env bash
# One ~115-minute chunk of the container share (d = 512) of the held-out scaling study, 4 cores.
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DEADLINE=$(( $(date +%s) + ${CHUNK_SEC:-6900} ))
OUT=/tmp/claude-0/s/537907663463/scratchpad/results_scale
mkdir -p $OUT
# one-time migration: state/progress files of the first chunk carried the step budget in their name
for f in $OUT/state_*_T*.pkl $OUT/prog_*_T*.json; do
  [ -e "$f" ] && mv "$f" "$(echo "$f" | sed -E 's/_T[0-9]+\.(pkl|json)$/.\1/')"
done
python3 scale_tasks.py container $OUT > $OUT/todo.txt
if [ ! -s $OUT/todo.txt ]; then echo NOTHING_LEFT; exit 0; fi
echo "$(date) chunk start, $(wc -l < $OUT/todo.txt) tasks left" >> $OUT/driver.log
xargs -P 4 -n 4 sh -c 'python3 heldout_scale.py "$0" "$1" "$2" "$3" '$OUT' >> '$OUT'/log_$0_d$1_s$2_T$3.txt 2>&1' < $OUT/todo.txt
echo "$(date) chunk end" >> $OUT/driver.log
echo CHUNK_DONE
