# Sources and candidate techniques

Read 14 November 2026. These references informed method interpretation; no external data, pretrained weights or third-party competition code were added.

- Competition description and supplied walkthrough: per-second F1, whole-night validation, current-vs-past spectrum and hypnogram inputs. Local original notebook remains untouched.
- scikit-learn DBSCAN: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html — density clusters and core samples. DBSCAN has no native prediction rule for unseen observations. Our experiment explicitly scores distance to a fitted core point after fit-only scaling/PCA; it is a documented extension, not native DBSCAN prediction. The online stable docs describe a newer version; actual runs use scikit-learn 1.7.2.
- PhysioNet 2018 author paper, sleep arousal detection using scattering transforms and recurrent networks: https://arxiv.org/abs/1810.08875 — motivation for multi-scale signal features. Our Haar-energy experiment is simpler and is not a reproduction of the scattering/recurrent model.
- PhysioNet/CinC 2018 author papers: https://physionet.org/files/challenge-2018/1.0.0/papers/ — useful future neural-model references. Different data and scoring; their reported scores cannot be compared directly with this competition.

Anomaly detection is not inherently arousal detection: artifacts and ordinary sleep transitions can also be unusual. Normal-only fitting uses training labels, so our autoencoder/DBSCAN experiments are semi-supervised. Test labels are never used.
