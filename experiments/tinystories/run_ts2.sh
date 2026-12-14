#!/usr/bin/env bash
# (v2: 2000-step cap, patience 750) One ~27-minute chunk of the TinyStories sweep on the workstation. Re-run until it prints NOTHING_LEFT.
# 12 parallel jobs pinned to cores 4..15 (cores 0-3 left free). Runs checkpoint and stop at DEADLINE.
cd "$(dirname "$0")/.."  # adjust to where the code lives
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DEADLINE=$(( $(date +%s) + 1620 ))
export TSDATA=tinystories/data/ts_prep.npz MAX_STEPS=2000 PATIENCE=750
OUT=tinystories/results
mkdir -p $OUT
.venv/bin/python tinystories/ts_tasks.py $OUT > $OUT/todo.txt
if [ ! -s $OUT/todo.txt ]; then echo NOTHING_LEFT; exit 0; fi
echo "$(date) chunk start, $(wc -l < $OUT/todo.txt) tasks left" >> $OUT/driver.log
xargs -P 12 --process-slot-var=SLOT -n 4 sh -c 'taskset -c $((SLOT + 4)) .venv/bin/python tinystories/ts_train.py "$0" "$1" "$2" "$3" tinystories/results >> "tinystories/results/log_$0_d$1_S$3_s$2.txt" 2>&1' < $OUT/todo.txt
echo "$(date) chunk end" >> $OUT/driver.log
echo CHUNK_DONE
