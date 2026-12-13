#!/bin/bash
#SBATCH --job-name=beacon-despiked-final
#SBATCH --partition=prod10
#SBATCH --gres=gpu:nvidia_a100_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/beacon
run="despiked-final-${SLURM_JOB_ID}"
work=~/scratch/beacon/"$run"
results="$project/results/$run"
mkdir -p "$work" "$results"
trap 'rsync -a "$work/" "$results/"' EXIT
export BEACON_DATA="$project/data"
(cd "$BEACON_DATA" && sha256sum --quiet -c SHA256SUMS)
cd "$1"
"$project/venv/bin/python" -u experiments/fullnight_despiked_candidate.py train "$work"
