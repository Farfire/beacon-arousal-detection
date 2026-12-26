#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --time=16:00:00
#SBATCH --output=%x-%j.out
# Usage: osf_chain.sbatch MODELS [extra args]: V1 and LONO for all seeds first, then CV10 (needed for Kaggle files)
C=~/beacon/code-osf; R=~/beacon/results/a45; M=$1; shift
rc=0
bash $C/slurm/osf.sbatch $C $R --models $M --protocols v1,lono "$@" || rc=1
bash $C/slurm/osf.sbatch $C $R --models $M --protocols cv10 "$@" || rc=1
exit $rc
