# Registry champion preservation — 2026-11-21

Problem: refresh_registry.py sorted development F1 and implicitly replaced champion snapshots, including explicitly unpromoted results. It also rebuilt entries without their outcome/next_step decision fields.

Small fix: preserve prior entry metadata before updating aggregate/provenance fields; remove automatic champion assignments. Champion approval remains a separate explicit decision. Missing protocols acquire no implicit champion; existing snapshots stay unchanged. Public champion is untouched. Canonical existing branch attribution still wins.

Validation: unittest temp repository with a higher unpromoted candidate and new protocol, preserving local/public/protocol champion dictionaries and outcome/next_step while updating result commit. A separate dry run against a temporary copy of the actual100-entry index scanned15 local worktrees; all champion snapshots and recorded decisions remained exactly unchanged. No real registry was written during validation.

No automatic merge. Main retains its old executable until this branch is reviewed/integrated; do not invoke main's refresh_registry.py meanwhile. Worktree branch experiment/2026-11-21-registry-preservation; code/test commit a593b56. No data, model, cache or full predictions included. Run .venv/bin/python -m unittest discover -s tests -p test_registry_preservation.py from the worktree with the project's environment.
