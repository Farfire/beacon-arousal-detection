#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
# Usage: sbatch -p prod10 slurm/osf.sbatch CODE_DIR RUN_DIR [trainer args]
set -euo pipefail
C=$1; O=$2; shift 2; mkdir -p "$O"; source ~/beacon/venv/bin/activate
python "$C/experiments/osf/osf_train.py" ~/beacon/data/a41 ~/beacon/weights/osf_backbone.pth "$O" "$@"
