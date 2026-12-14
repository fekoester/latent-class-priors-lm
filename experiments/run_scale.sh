#!/usr/bin/env bash
# One ~27-minute chunk of the held-out scaling study on the 16-core workstation (run in its own copy,
# with a venv holding jax/optax). Re-run until it prints NOTHING_LEFT.
# 14 parallel jobs, each pinned to its own core (cores 2..15), leaving cores 0-1 free.
# Every run checkpoints and stops cleanly at DEADLINE, so the next chunk resumes it.
cd "$(dirname "$0")"  # adjust to where the code lives
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DEADLINE=$(( $(date +%s) + 1620 ))
mkdir -p results_scale
# one-time migration: state/progress files of the first chunk carried the step budget in their name
for f in results_scale/state_*_T*.pkl results_scale/prog_*_T*.json; do
  [ -e "$f" ] && mv "$f" "$(echo "$f" | sed -E 's/_T[0-9]+\.(pkl|json)$/.\1/')"
done
.venv/bin/python scale_tasks.py workstation results_scale > results_scale/todo.txt
if [ ! -s results_scale/todo.txt ]; then echo NOTHING_LEFT; exit 0; fi
echo "$(date) chunk start, $(wc -l < results_scale/todo.txt) tasks left" >> results_scale/driver.log
xargs -P 14 --process-slot-var=SLOT -n 4 sh -c 'taskset -c $((SLOT + 2)) .venv/bin/python heldout_scale.py "$0" "$1" "$2" "$3" results_scale >> "results_scale/log_$0_d$1_s$2_T$3.txt" 2>&1' < results_scale/todo.txt
echo "$(date) chunk end" >> results_scale/driver.log
echo CHUNK_DONE
