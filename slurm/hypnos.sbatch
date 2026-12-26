#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
C=~/beacon/code-hyp; R=~/beacon/results/a47; F=~/beacon/data/hypnos; source ~/beacon/venv/bin/activate; export HF_HOME=~/beacon/weights/hf PYTHONPATH=$C/vendor  # Hypnos source from GitHub: the PyPI package 0.3.0 lacks hypnos.data
python $C/experiments/osf/hypnos_features.py ~/beacon/data/a41 $F
for p in v1,lono cv10; do bash $C/slurm/osf.sbatch $C $R --models hyp_frozen_tcn,hyp_frozen_fuse --protocols $p --feats $F; done
