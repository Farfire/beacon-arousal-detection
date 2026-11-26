# Reproduce the recovery

Run from the research-recovery worktree. Dependencies and versions are in environment.json. The project venv and the existing ignored LightGBM/XGBoost vendor directory are reused; no installation or external-data download is required for this machine. Historical feature, score and model caches remain in their original ignored worktrees. The source commits for those branches are in reports/research_index.json; this branch does not merge their code into main.

```sh
export PYTHONPATH="src:experiments:../temporal-queue/experiments:../channel-montage/experiments:../extended-research/artifacts/extended_research/python"
common=(--data "../../beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data" --psd ../arousal-morphology/artifacts/arousal_morphology --contrast ../spectral-contrasts/reports/spectral_contrasts/cache --out artifacts/research_recovery)
for fold in 0 1 2; do
  ../../.venv/bin/python experiments/recovery_search.py search "${common[@]}" --fold "$fold" --families lgb xgb
done
for fold in 0 1 2; do
  ../../.venv/bin/python experiments/recovery_search.py final "${common[@]}" --fold "$fold"
done
../../.venv/bin/python experiments/extended_replay.py grid "${common[@]}" --queue ../temporal-queue/artifacts/temporal_queue --channel ../channel-montage/artifacts/channel_montage
../../.venv/bin/python experiments/recovery_audit.py --project ../.. --new artifacts/research_recovery --out reports/research_recovery/audit.json
../../.venv/bin/python experiments/recovery_compare.py --project ../.. --new artifacts/research_recovery --out reports/research_recovery/comparison.json
../../.venv/bin/python experiments/recovery_features.py --project ../.. --out reports/research_recovery/feature_verification.json
../../.venv/bin/python experiments/recovery_replay.py --project ../.. --out artifacts/research_recovery
```

Every search cell and final fold checkpoints separately. The original 48 HGB/CatBoost JSON cells were copied into the ignored output grid before resuming; their reported inner fits cannot be replayed because individual inner scores were not saved originally. The remaining cells save their inner scores locally. For a complete fresh search instead of recovery, include all four families and expect additional runtime; this has NOT been run in this campaign.

Use recovery_search.py for tree fitting on this Mac: its import order avoids the observed native-runtime conflict. It does not change estimators or silently suppress runtime warnings. The copied supervisor preserves the venv Python symlink; the prior 40 failed rotation jobs were not restarted. Tests cover its child interpreter/imports, not completion of the rotation campaign.

Source replay matches all 1176 columns of the ten inherited expanded caches. An independent direct-window implementation also agrees on the unsmoothed columns. Its smoothed calculation differs in four near-zero-power cells by at most0.007103 numeric units due to running-sum rounding; these diagnostic values and original failed prefix-sum attempt remain local. The fitting cache was not changed.

All scores are exploratory: the same ten nights have been used repeatedly. Final estimator samples match V1, while nested selection has an additional label/compute budget. Inherited difficulty-weighted fits additionally consume proxy labels beyond the final60k and are not strict matched-budget V1 ablations. No external compact-model score is used to choose Beacon settings.
