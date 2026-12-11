#!/bin/bash
# Usage: sbatch -J NAME slurm/fullnight_neural.sbatch GRID "PROTO:FOLD ..." [NORM]
#SBATCH -p prod10
#SBATCH --gres=gpu:nvidia_a100_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
P=beacon; GRID=$1; JOBS=$2; NORM=${3:-robust}
W=~/scratch/$P/runs/fullnight; R=~/$P/results/fullnight
mkdir -p "$W/neural" "$R/neural"
trap 'rsync -a "$W/neural/" "$R/neural/"' EXIT
export BEACON_DATA=~/$P/data
source ~/$P/venv/bin/activate
cd ~/$P/code/experiments
nvidia-smi -L
for J in $JOBS; do
  python fullnight_neural.py ${J%%:*} ${J##*:} "$GRID" "$W/neural" "$NORM"
  rsync -a "$W/neural/" "$R/neural/"
done
