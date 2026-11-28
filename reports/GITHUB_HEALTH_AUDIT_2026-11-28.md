# GitHub health audit — 2026-11-28

## Beacon

- Local `main` matched `origin/main` at `b48fdbb` during the audit. `baseline/run.log` and `inspect_data.ipynb` were untracked and absent from GitHub; both are included with this audit update. Neither contains a data payload; the notebook reads the ignored local dataset.
- Checked local branch tips without upstream tracking: the three merged docs branches and `experiment/2026-11-26-extended-research` are present on `main`; the active `experiment/2026-11-28-duration-prior` SHA (`f18f60b`) exists on GitHub. Its local branch simply lacks upstream configuration; its experiment files are already published.
- `main` has no branch protection. Actions allow all actions and do not require SHA pinning. Secret scanning and Dependabot alerts are disabled. No GitHub Actions workflows are configured. This prevents automated checks and makes direct pushes and future workflow changes less guarded.
- `RULES.md` and `AGENTS.md` correctly prohibit committing raw data, credentials, caches and models and require whole-night splits and fit/calibration/validation separation. GitHub settings do not enforce those rules; explicit staging and branch-only development remain essential.
- No credential-shaped strings were found by the local working-tree scan. This was not a historical secret scan; GitHub secret scanning is disabled.
- Beacon remains private, so its detailed research reports are not visible to recruiters from your public profile.

## Transaction foundation models (SIA)

- The local SIA checkout was clean and matched `origin/main` at `f8c036d18d3554994384e49a3064143c4f86ce02`.
- GitHub contains the repository documentation, scripts, approaches and compact results. No Actions workflows were found, so GitHub provides no automated test or quality status for this repository.

## HotpotQA

- Two repositories exist: [hotpotqa-rag](https://github.com/Farfire/hotpotqa-rag) and [hotpotqa-multihop-rag](https://github.com/Farfire/hotpotqa-multihop-rag). The latter is the active multi-hop project and has a CI workflow.
- Fixed the import ordering in `scripts/ask.py` and pinned GitHub Actions to full commit SHAs with read-only workflow permissions. The new CI run `46148759459` passed after the previous run `40092625012` had stopped at Ruff. The local suite also passes: **22 passed**.
- The repository tracks `models/reranker-hardneg/model.safetensors` at about **87 MiB**. Its README and `NOTICE.md` explicitly document the checkpoint and its upstream license; this repository has no `AGENTS.md` file. It is below GitHub's 100 MiB single-file limit, though storing large weights in Git makes clones heavier. Consider Git LFS or a release if the model grows. (The previous audit incorrectly attributed a no-model-files rule to this repository; that rule belongs to the separate transaction-foundation-models project.)
- The active HotpotQA CI workflow passes and its README now displays a status badge. Both HotpotQA repositories' `main` branches lack branch protection. The smaller `hotpotqa-rag` repository has no CI workflow, so its status cannot be inferred from the active project's CI.

## Mistral Documentation RAG and profile

- Added a public [profile README](https://github.com/Farfire/Farfire) featuring the two public projects and retrieval metric caveat; updated the public Mistral repository description and topics.
- Corrected the Mistral setup key to `MISTRAL_API_KEY`, added an ignored `.env` pattern and `.env.example`, removed secret copying from the Docker image, documented index generation, and removed the duplicate stale frontend lockfile.
- Replaced server-global conversation history with request-local history, bounded request sizes, and stopped returning provider exception details to clients. Added two conversation-isolation unit checks.
- Updated vulnerable frontend dependencies. `npm audit` reports **0 vulnerabilities**; frontend lint and production build pass. Mistral CI run `46148869683` passed. Docker Compose configuration validates; a full API run still requires the user's Mistral API key and vector-index build.
- The Mistral `main` branch has no branch protection; its CI badge is now shown in the README.
- The SIA transaction-foundation-models repository is private and therefore not visible to recruiters. It has no automated CI workflow.

## Recommended follow-up

1. Add branch protection and require CI on public `main` branches; HotpotQA and Mistral CI now pass and pin third-party Actions.
2. Enable secret scanning and Dependabot alerts where available, and consider moving large checkpoints out of Git if clone size grows.
3. Keep generated logs and local-data inspection notebooks free of embedded data, and explicitly review staged files before each push.
4. If recruiters should inspect Beacon or SIA, prepare a public-safe version; both repositories remain private.
5. Add lightweight CI to Beacon and SIA so changes receive automated test and lint checks.
