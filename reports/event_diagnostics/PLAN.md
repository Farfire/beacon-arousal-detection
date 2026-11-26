# Event diagnostics and spectral changes

Descriptive unit: a maximal run of positive one-second labels. Show the 5th and 95th duration percentiles. For frozen original-V1 held-out predictions, descriptive difficulty is recall on the true run: 0%, >0 to <80%, and ≥80%; distinguish false alerts, split/merged intervals and boundary errors. Plot up to four examples per category across different nights when possible. Use a three-duration view; keep axes consistent and show the annotated and predicted spans. For a descriptive channel contrast, compare a run with the two equally long adjacent, fully negative windows. Mark a response if a band or amplitude changes by ≥3 dB and exceeds the before-to-after difference. These ranks cannot establish predictive channel utility.

First-wave models: one fixed tree model for absolute bandpower, one adding before/after deltas for half windows of 1, 2 and 4 seconds, one adding historical top-five spectral peak turnover (2, 30, 3600 seconds and since start), and one excluding ECG from every feature of the change model. Score an additional nontrained vote for K=1,3,5 channels changing in at least two bands. Use 2-second Hann spectra, 0.5–30 Hz bands and 1-second grid; HGB settings fixed in script. Per-window and rolling references are deterministic signal features. Calibrate per original V1 (42 + fold, 60k fit rows, 201 quantiles, >=); no reused validation tuning. The centered spectral features and explicit future half windows are offline. Compare with retained references, verify waveform/prediction alignment, and report any changed library versions. No external weights or submission.

## Run on the original Mac

Run these commands from this branch. Pass the original data path to the diagnostic. For the fixed benchmark, the original folder name is resolved relative to the idea worktree; a local ignored symlink to the original data folder is sufficient. Use the Mac's existing project Python environment.

```sh
python experiments/event_diagnostics.py --data /path/to/original-data \
  --predictions /path/to/hgb_multiscale_combined_smooth5_predictions.csv
python experiments/spectral_change_baselines.py
```

Use the frozen V1 validation CSV from the multiscale experiment branch with columns `record,second,fold,target,prediction`. If the file is unavailable, rerun `experiments/multiscale.py combined_smooth5` from its original branch with its data and caches as documented there. The diagnostic can run without predictions and then renders an uncategorized plate. Outputs and waveform extracts stay local under ignored `artifacts/`. Diagnostic ranks describe amplitude and band-power response for events with clean immediately adjacent windows; the separate ECG comparison tests its predictive value. There is no fresh Beacon fit in the Cloud workspace because the labelled signals are on the original Mac.

With predictions, `arousal-montage.png` combines every available difficulty category into one image. The separate `easy.png`, `partial.png` and `missed.png` plates let you zoom into a category.
