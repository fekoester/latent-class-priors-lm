#!/bin/bash
# overnight queue 13->14 Dec 2026 (priority order), 2 workers, no new run after 11:30 JST (DEADLINE)
#  A: crossover confound: oracle classes come from the full corpus, so at S1/S4 use train-split classes
#  B: regularized exact table (decay toward 0 / row dropout) and hierarchical shrinkage toward the class vector
#  E: rank-2 learned word table, parameter-matched to the class code
#  D: more seeds for the random-class control at d128 S16
#  C: 4-layer models
#  F: d256 at S1/S4
cd "$(dirname "$0")"
export OUT=runs_bpe512 DEADLINE=1797215400
q() { ARMS=$1 DS=$2 SS=$3 SEEDS=$4 bash run_bpe_local.sh 2; }
q intrain,inrand 128,64 4,1 0,1,2
q inexclst 128,64 1,4,16 0,1,2
q inexact-wd1,inexact-wd4,inexact-wd16,inexact-dr30,inexact-dr60 128,64 1,4 0,1,2
q inexclst-wd4,inexclst-wd16 128,64 1,4 0,1,2
q inexact-wd4 128,64 16 0,1,2
q inexact-r2 128,64 1,4,16 0,1,2
q plain,intrain,inrand 128 16 3,4,5
q plain-L4,intrain-L4,inrand-L4,inexact-L4,inexclst-L4 128 16 0,1,2
q plain-L4,intrain-L4,inexact-L4 128 1 0,1,2
q plain,intrain,inexact,inexclst 256 1,4 0,1,2
echo "$(date) overnight queue finished"
