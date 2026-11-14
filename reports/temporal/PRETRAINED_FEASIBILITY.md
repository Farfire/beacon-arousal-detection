# Pretrained sleep-model feasibility — checked 2026-11-14

No external checkpoint or dataset was downloaded. This is an actionable compatibility review, not a claimed transfer-learning experiment.

## DeepSleep: original arousal model

The original authors publish `weights_01.h5`, a Keras/TensorFlow1-era inference script and training code. Their README names PhysioNet2018 as training data. The repository's license is MIT text, although its copyright section contains unresolved merge-conflict markers; retain provenance and clarify that ambiguity before redistributing modified pretrained material. [Authors' repository](https://github.com/GuanLab/DeepSleep), [license](https://github.com/GuanLab/DeepSleep/blob/master/LICENSE).

Direct inference is incompatible with the present inputs. The authors' actual prediction code selects five inputs: one shuffled EEG/EOG channel, one respiratory-effort channel, chin EMG, airflow and ECG; it applies a stored reference-distribution transform. Beacon lacks respiratory effort and airflow. Blindly mapping columns or filling absent signals with zeros would be a new unvalidated model, not faithful pretrained inference. [Original prediction code](https://github.com/GuanLab/DeepSleep/blob/master/predict.py).

## DeepSleep2: modern PyTorch checkpoint route

The maintained author repository includes four pretrained configurations and a compact arousal-segmentation network. Checkpoints are shipped in `models/`; cloning the complete history/tree is around0.9GB, so download only a pinned selected checkpoint if proceeding. Code uses MIT licensing. [Repository and checkpoint instructions](https://github.com/rfonod/deepsleep2), [MIT license](https://github.com/rfonod/deepsleep2/blob/main/LICENSE).

The best advertised configuration's actual config selects all13 channels. It therefore requires missing respiratory effort, airflow and oxygen-saturation signals in addition to brain, eye, muscle and heart inputs. [model_2 hyperparameters](https://raw.githubusercontent.com/rfonod/deepsleep2/main/models/model_2/hyperparameters.txt). The architecture has an explicit13-channel input layer; changing that layer invalidates direct weight compatibility. [Architecture](https://raw.githubusercontent.com/rfonod/deepsleep2/main/architectures/architecture_v1.py).

The published recipe is200Hz raw-signal segmentation; Beacon is250Hz with per-second labels. Common matching channels include F3-M2, C3-M2, C4-M1, O1-M2, O2-M1, chin EMG and ECG. F4-M1 is not stored directly, but can be reconstructed as F4-O2 + O2-M1 from Beacon channels5 and7, assuming matched units, timing and filtering. Thus all six requested EEG derivations are potentially available; the respiratory/oxygen inputs remain absent. EOG reference conventions require source-dataset confirmation. Antialias resampling by4/5 handles250→200Hz but cannot fix absent modalities or electrode references. The PhysioNet target emphasizes non-apnea arousals, whereas the Beacon task labels its supplied cortical arousals; use independent calibration rather than transplanting a threshold. [Authors' dataset description](https://github.com/rfonod/deepsleep2#dataset).

**Actionable route:** (1) pin source commit and selected weight hash; (2) audit training IDs against original Dreem identifiers; (3) adapt the first convolution to the actually available montage, initialize compatible encoder weights and replace the output head; (4) fine-tune only on each fit fold, calibrate on inner nights, and evaluate outer nights. Missing channels need an explicitly trained adaptation; do not report zero-filled plug-in predictions as validated transfer learning. Whole-night backpropagation and the native full-length tensors also merit a separate GPU/memory budget.

## U-Sleep: staging backbone, not an arousal checkpoint

U-Sleep provides a reusable temporal representation for sleep stages, using an EEG/EOG pair with internal128Hz resampling. Its original paper explicitly treats DOD-H and DOD-O as held-out cohorts, with no use in model building or training; this supports a promising historical checkpoint route. Later checkpoint versions still require their own dataset manifest audit. It predicts sleep stages, so a learned arousal head must be trained and evaluated locally. [Original U-Sleep paper](https://www.nature.com/articles/s41746-021-00440-5).

The code repository is MIT, while the advertised pretrained service has separate research/commercial routes; a software license is not proof of unrestricted checkpoint/service rights. The official README directs pretrained usage to the service. Do not upload competition data to that service: data must remain within the competition. Request/download authorized local weights with explicit provenance instead. [Official repository](https://github.com/perslev/U-Time).

## Overlap assessment

PhysioNet2018 and Dreem DOD-O are named as different source cohorts, but that fact alone does not prove no subject overlap. Beacon record numbers0–14 do not expose source subject IDs. Treat overlap as **unverified** until comparing original subject manifests or getting a documented mapping. Original U-Sleep's DOD-O holdout statement is stronger historical evidence, but does not automatically apply to current/fine-tuned checkpoints.

## Recommendation

The strongest immediate feasible experiment is the new local supervised temporal convolution model in this branch. A carefully licensed local U-Sleep encoder is a plausible next transfer-learning route; DeepSleep2 needs channel adaptation and a deliberate compute budget. No pretrained accuracy claim can be made from this feasibility review.
