# External source eligibility screen — 2026-11-20

Read-only primary-source screen; no weights, signals or external annotations downloaded, installed or fitted. No external candidate counted as a tested detector. Access date2026-11-20 Europe/Paris.

## PhysioNet Challenge2018: reject as a directly comparable untouched evaluation
https://physionet.org/content/challenge-2018/1.0.0/
Official source: MGH,994 labelled training subjects; signals200Hz and sample-level targets. Target definition includes extra margins around non-apnea events; wake/apnea/hypopnea regions have ignored-1 labels. License: Open Data Commons Attribution1.0 as displayed in Access section. Competition here uses250Hz,12specific derivations and binary1Hz targets. Channel-by-channel mapping and source overlap are unverified. Label margins and ignored regions differ, so this is not an interchangeable benchmark; no resampling/download undertaken. A future separately versioned transfer study must resolve derivations, labels, sampling, scoring and cohort overlap first.

## Dreem DOD-O / RobustSleepNet: reject external weights until overlap resolved
https://github.com/Dreem-Organization/dreem-learning-open
https://raw.githubusercontent.com/Dreem-Organization/dreem-learning-open/master/README.md
Repository MIT; README describes hypnogram/sleep-stage outputs and signals. Dataset rights need checking independently of code license. Competition recordings.csv and channels.csv name cohort dodo. This is a warning of possible same-cohort overlap, not proof of matching subjects: competition record IDs do not expose a subject mapping. README does not establish independent1Hz arousal ground truth. No eligible new labelled nights established.

https://github.com/Dreem-Organization/RobustSleepNet
https://raw.githubusercontent.com/Dreem-Organization/RobustSleepNet/main/LICENSE
https://raw.githubusercontent.com/Dreem-Organization/RobustSleepNet/main/scripts/train/config/memmaps_description/dodo.json
Author repository MIT code; precise weight-training split/rights still require verification. DODO configuration names the same eight EEG derivations, two EOG and EMG as competition (ECG not included), resamples60Hz and uses IQR normalization. Model task is sleep-stage classification with30s epochs, not1Hz arousal detection. Pretrained features could be a future transfer idea only after proving no fit/calibration/validation/test-night overlap. Reject downloading/reusing these weights now; no claimed pretrained comparison or measured performance.

## Decision
Independent labelled-night validation remains unresolved. Preserve development-score caveat and do not use either source to justify Kaggle promotion. Next source work: authoritative competition cohort provenance plus subject-level exclusion list and explicit arousal annotation availability, before any download. Do not contact hosts/other teams automatically.
