#!/bin/bash
#SBATCH --job-name=beacon-short
#SBATCH --partition=prod10
#SBATCH --gres=gpu:nvidia_a100_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
set -euo pipefail

project=~/beacon
run="short-arousal-${SLURM_JOB_ID}"
work=~/scratch/beacon/"$run"
results="$project/results/$run"
mkdir -p "$work" "$results"
trap 'rsync -a "$work/" "$results/"' EXIT
export BEACON_DATA="$project/data"
export BEACON_MODELS=tcn
unset BEACON_EPOCHS
cd "$1"
(cd "$BEACON_DATA" && sha256sum --quiet -c SHA256SUMS)
done_count=0
for protocol in v1 lono; do
  fold_count=$("$project/venv/bin/python" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["folds"]))' "configs/$([ "$protocol" = v1 ] && echo cv || echo lono_v1).json")
  for ((fold=0; fold<fold_count; fold++)); do
    for variant in cuda_control short_weight_2x; do
      weight=1
      if [[ "$variant" = short_weight_2x ]]; then weight=2; fi
      for seed in 0 1; do
        BEACON_SHORT_WEIGHT="$weight" "$project/venv/bin/python" -u experiments/fullnight_neural.py \
          "$protocol" "$fold" "one:tcn,rankgauss,256,sqrt,0.1,$seed" "$work/$variant"
        done_count=$((done_count + 1))
        printf '%s\n' "$done_count" > "$results/progress.tmp"
        mv "$results/progress.tmp" "$results/progress"
      done
    done
  done
done
