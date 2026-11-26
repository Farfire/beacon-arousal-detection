"""Load tree OpenMP runtime before torch on macOS, then run the unchanged grid."""
import os

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'

# Import order avoids the observed torch-first libomp initialization crash.
# https://github.com/autogluon/autogluon/issues/5793
import lightgbm
import xgboost
from extended_grid import main

if __name__ == '__main__':
    main()
