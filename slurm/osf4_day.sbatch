#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --time=23:00:00
#SBATCH --output=%x-%j.out
# Approach 48: OSF reads F3 and O1/O2 in a second pass. Frozen heads first (minutes), then fine-tuning. Workers share the work through .claim files.
set -uo pipefail
C=$1; R=~/beacon/results/a48; mkdir -p $R; cp "$0" $R/job.sh
run() { bash $C/slurm/osf.sbatch "$C" $R "$@"; }
run --models osf4_ft_fuse --protocols v1 --seeds 0 --folds 0 || exit 1  # the largest model first: stops at once if memory is short
run --models osf4_frozen_fuse --protocols v1,lono,cv10 || echo 'frozen part failed, going on with fine-tuning'
run --models osf4_ft_fuse --protocols v1,lono || exit 1
run --models osf4_ft_fuse --protocols cv10
