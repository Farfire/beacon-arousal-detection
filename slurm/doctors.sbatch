#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
# Usage: sbatch -p prod40 --gres=... slurm/doctors.sbatch CODE_DIR RUN_DIR SHARD_OFFSET SHARDS_HERE SHARDS_TOTAL [extra trainer args]
set -uo pipefail
C=$1; O=$2; OFF=$3; N=$4; T=$5; shift 5
mkdir -p "$O"; source ~/beacon/venv/bin/activate
pids=()
for ((i=OFF; i<OFF+N; i++)); do
  python "$C/experiments/doctors_train.py" ~/beacon/data/a41 "$O" --jobs "$i/$T" "$@" > "$O/shard_$i.log" 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
