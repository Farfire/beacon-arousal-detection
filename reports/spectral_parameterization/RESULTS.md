# Spectral peak/background feasibility — no classifier promotion

Plan preregistered2026-11-25 (4b4c049); completed after Paris midnight2026-11-26. This is a label-free diagnostic, not a new predictive CV result. Original112 model entries, protocols, public/local champions and approvals remain unchanged.

## Decision
Frozen FOOOF settings fail both prespecified engineering gates. Stop classifier implementation for this variant, do not select the trimmed band or knee model post hoc. ZERO Kaggle submissions, no final-test refit/artifact and no new F1/precision/recall measured. This does not establish that every spectral decomposition is useless.

## Exact work and results
10 cached training nights ×32 nonoverlapping30s blocks ×8 EEG derivations =2560 distinct spectra;3 fixed diagnostics =7680 attempted spectral fits. No fresh waveform, target, sleep-stage or test-recording reads. Reused4s Tukey Welch PSDs/.25Hz bins; producer hashes checked. No across-night preprocessing fit. TwoCPUthreads. Settings/versions/resolved defaults/package hashes/per-night aggregates in audit.json; individual spectra/fits remain ignored locally.
Primary fixed3–30Hz:798/2560 (31.171875%) satisfy finite fit, squared correlation>=.9 and mean absolute log10-power error<=.1, below required95%. Paired fixed3–30 versus3–25 exponent stability:889/2560 (34.7265625%) differ by<=.25, below required90%. Median absolute exponent change.3024519343;90th percentile.5062342595. These are heuristic engineering thresholds, not universal scientific cutoffs.

- fixed_3_30: finite2560/2560; quality798/2560; median squared correlation0.971886507, median absolute log10 error0.105902511; exponent quantiles[min,p10,median,p90,max]=[-0.08941576227159498, 1.5643191167250412, 2.673918666935718, 3.483276200337084, 4.180137141074284]; exceptions0.
- fixed_3_25: finite2560/2560; quality1167/2560; median squared correlation0.962814510, median absolute log10 error0.100635776; exponent quantiles[min,p10,median,p90,max]=[-0.6524948745173607, 1.2607536817742373, 2.3320093603972483, 3.1916424017529827, 4.02844667563192]; exceptions0.
- knee_3_30: finite2556/2560; quality1090/2560; median squared correlation0.972977558, median absolute log10 error0.102371873; exponent quantiles[min,p10,median,p90,max]=[-0.671877246293517, 2.9671674819416416, 4.9126089146342125, 6.575372734977294, 13.450665568934095]; exceptions4.

The knee mode has4 genuine fitting failures:2 simple-background and2 robust-background optimization failures. All emitted fit warnings count0; FOOOF suppresses some solver warnings internally, so no blanket absence-of-optimizer-warning claim. Import emits its package-deprecation notice; version1.1.1 remains pinned. The reported private settings are constructor defaults; actual fitting explicitly enables debug mode so failures raise and are recorded. No classifiers remain unfinished.

## Synthetic controls and limitations
Basic synthetic controls pass: pure exponent error5.16e-09, two-peak exponent error0.003494560, gain×1e-12 exponent change1.15e-08;5 invalid inputs rejected. The known exponent is2.5. Broad boundary peaks give2.756176922 on3–30 versus3.304056616 on3–25 despite unchanged true background. Knee case k25/exponent2.5 has knee frequency~3.62Hz near lower boundary: identification is limited. No thresholds were attached to these stress cases. Pointwise synthetic log-noise is not a full simulation of finite-window Welch noise.

![Synthetic spectral examples](synthetic.png)

All plotted data are synthetic. Compare the orange estimated background with the dashed known background, especially in the middle broad-edge example. The illustrative35Hz lowpass is not an estimate of Beacon acquisition response; its modest effect here does not prove real3–30Hz immunity.

Unknown acquisition transfer function, noise floor, boundary peaks and curved backgrounds limit physiological interpretation. Good squared correlation is insufficient evidence for accurate background recovery.30s averaging may hide brief arousals; event-scale suitability is untested. No label-free gate is an untouched predictive validation; all real spectra come from reused development recordings.

## Per-night primary quality and range sensitivity (all256 spectra/night)

- Night0: quality45/256 (17.578125%); stable105/256 (41.015625%).
- Night1: quality39/256 (15.234375%); stable35/256 (13.671875%).
- Night2: quality67/256 (26.171875%); stable78/256 (30.468750%).
- Night3: quality76/256 (29.687500%); stable77/256 (30.078125%).
- Night4: quality69/256 (26.953125%); stable39/256 (15.234375%).
- Night5: quality85/256 (33.203125%); stable125/256 (48.828125%).
- Night6: quality124/256 (48.437500%); stable148/256 (57.812500%).
- Night7: quality114/256 (44.531250%); stable131/256 (51.171875%).
- Night8: quality52/256 (20.312500%); stable54/256 (21.093750%).
- Night9: quality127/256 (49.609375%); stable97/256 (37.890625%).

## Verification and reproduction
Independent verifier imports no FOOOF fitter. It checks all input/output/package/script/protocol hashes; recomputes squared Pearson correlation and MAE against input log10 power, fixed/knee background equations for7676 finite fits, all night/pooled counts, and2560 paired sensitivities. See verification.json. It verifies arithmetic and provenance, not biological ground truth. Plot visually reviewed. Runtime of final diagnostic run: 110.72543692588806s; exact versions are in audit.json.

Check out idea branch experiment/2026-11-25-spectral-parameterization and prepare its ignored cache/vendor with the pinned wheel in package_provenance.json using pip --no-deps --target. Adjacent spectral-slope worktree must be at4be0417 with its verified cache generated by its own script. From the idea worktree, use the project Python environment to run experiments/spectral_parameterization_audit.py, then experiments/spectral_parameterization_verify.py. Original configs/cv.json hash remains unchanged. Local cache/failures.jsonl retains implementation-attempt diagnostics; no additional model configurations were selected.

## Sources, live state and next action
All exact source URLs/licenses/access date are preregistered in PLAN.md. Authors software Apache2.0 confirmed in downloaded wheel; wheel SHA256 verified against PyPI metadata. No external data/weights downloaded. Gerster et al.2022 primary indexed publisher/author method additionally checked: “FOOOF requires smooth input spectra”; fitting-range and filter-stopband caveats motivate this diagnostic. Parent inspected actual source/package/artifacts; commis gathered primary leads and second reviewed supplied mathematical design only (no local file access).

Live Chrome checked2026-11-25 before Paris midnight: public bestF1 .74500, latest.65459, FARFIRE rank15, four historical Success uploads; no recent manual upload shown. Quota notice exactly: “You have 5 submissions remaining today. This resets in an hour.” This is a historical notice at report completion, never permission for a later upload. StrictONE/Kaggle-day maximum including manual uploads; refresh history/quota/reset before any future submission. No authentication/quota blocker at check. Public0.81 objective remains unmeasured. PRIVATE repo verified; original data, baseline history and user-untracked files untouched.

Next hypothesis in NEXT_HYPOTHESIS.md: review a small temporal model using richer normalized features, first inspect prior temporal failures and preserve V1 target sampling or version/rerun controls. Proposed only. Independent labelled-night and acquisition/export provenance, external data/weight rights and registry-preservation integration remain unresolved. Avoid unsafe main refresh_registry.py. No automatic merge, paid compute, CV/credential changes or team contact.
