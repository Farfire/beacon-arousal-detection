#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
# Usage: sbatch -p prod40 --gres=... slurm/doctors.sbatch CODE_DIR RUN_DIR WORKERS [extra trainer args]
set -uo pipefail
C=$1; O=$2; N=$3; shift 3
mkdir -p "$O"; source ~/beacon/venv/bin/activate
pids=()
for ((i=0; i<N; i++)); do
  python "$C/experiments/doctors_train.py" ~/beacon/data/a41 "$O" "$@" > "$O/worker_${SLURM_JOB_ID}_$i.log" 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
