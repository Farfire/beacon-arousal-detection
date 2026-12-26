#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --time=23:00:00
#SBATCH --output=%x-%j.out
# Four identical workers share all the work through .claim files. Approach 45 fine-tuning, its control, then Approach 46 (teacher and students).
set -uo pipefail
C=~/beacon/code-osf-next; R=~/beacon/results/a45; Q=~/beacon/results/a46; FT=osf_ft_tcn,osf_ft_fuse; mkdir -p $Q
run() { bash $C/slurm/osf.sbatch "$C" "$@"; }
run $R --models $FT --protocols v1,lono || exit 1
run $R --models $FT --protocols cv10 || exit 1
run $R --models osf_scratch_tcn --protocols v1,lono --seeds 0
n=0; until [ "$(ls $R/*/osf_ft_*_s?.json | wc -l)" -eq 230 ]; do n=$((n+1)); [ $n -gt 60 ] && { echo 'Approach 45 incomplete, stop'; exit 1; }; sleep 30; done
if mkdir $Q/teacher.lock 2>/dev/null; then
  source ~/beacon/venv/bin/activate
  python $C/experiments/osf/osf_teacher.py ~/beacon/data/a41 $Q/teacher $(ls -d ~/beacon/results/a4[1235]) && touch $Q/teacher.ok || touch $Q/teacher.failed
fi
until [ -e $Q/teacher.ok ]; do [ -e $Q/teacher.failed ] && exit 1; sleep 10; done
run $Q --models $FT --protocols v1,lono --pseudo $Q/teacher || exit 1
run $Q --models $FT --protocols cv10 --pseudo $Q/teacher
