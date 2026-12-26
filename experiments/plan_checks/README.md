# Checks behind the strategist's review of 2026-12-26

Run from the worktree root, on saved scores only (no training, one CPU thread each). First `dump.py lono`, `dump.py cv10` and `dump.py v1`, which cache the members' log-odds in `artifacts/plan_checks`.

- `oracle.py`: where F1 is lost.
- `members.py`: every model alone, 7 against 9 fit nights, agreement between models.
- `variants.py`: share of the pretrained models, light smoothing.
- `trees.py`: old trees in the mix. `hsmm.py lono`: duration prior.

These are diagnoses on the development nights. They choose nothing. Results: `reports/nights/EXPERIMENT_AUDIT.md` on `main`.
