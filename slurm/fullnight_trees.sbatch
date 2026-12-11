#!/bin/bash
# Usage: sbatch -J NAME slurm/fullnight_trees.sbatch   (13 folds, 4 processes x 2 threads)
#SBATCH -p prod10
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a100_1g.10gb:1
#SBATCH --mem=14G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
P=beacon; R=~/$P/results/fullnight/trees; mkdir -p "$R"
export BEACON_DATA=~/$P/data
source ~/$P/venv/bin/activate
cd ~/$P/code/experiments
{ for f in 0 1 2; do echo v1 $f; done; for f in $(seq 0 9); do echo lono $f; done; } | \
  xargs -P 2 -L 1 sh -c 'python fullnight_trees.py $0 $1 '"$R"' > '"$R"'/log_$0_$1.txt 2>&1'
