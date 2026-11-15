# Extended anomaly experiments

Five additional configurations use the original three-fold night protocol, uniform 60k fit selection followed by normal-only sampling, full calibration/validation nights and the shared201-quantile >= cutoff convention. AEs use 20k normal fit seconds; DBSCAN uses6k.

- dbscan_context_pca8_q70_min15: pooled F1 0.230966; settings {"eps_k_distance_quantile": 0.7, "feature_set": "context_changes", "kind": "dbscan", "max_normal_fit_seconds": 6000, "min_samples": 15, "pca_components": 8}.
  Actual optimizer iterations: [None, None, None]. Warnings: []
- dbscan_context_pca8_q95_min30: pooled F1 0.211471; settings {"eps_k_distance_quantile": 0.95, "feature_set": "context_changes", "kind": "dbscan", "max_normal_fit_seconds": 6000, "min_samples": 30, "pca_components": 8}.
  Actual optimizer iterations: [None, None, None]. Warnings: []
- dbscan_context_pca16_q95_min30: pooled F1 0.196374; settings {"eps_k_distance_quantile": 0.95, "feature_set": "context_changes", "kind": "dbscan", "max_normal_fit_seconds": 6000, "min_samples": 30, "pca_components": 16}.
  Actual optimizer iterations: [None, None, None]. Warnings: []
- autoencoder_context8_iter150: pooled F1 0.157230; settings {"alpha": 0.001, "batch_size": 256, "feature_set": "context_changes", "hidden_layer_sizes": [32, 8, 32], "kind": "autoencoder", "learning_rate_init": 0.001, "max_iter": 150, "max_normal_fit_seconds": 20000}.
  Actual optimizer iterations: [150, 137, 136]. Warnings: ["Stochastic Optimizer: Maximum iterations (150) reached and the optimization hasn't converged yet."]
- autoencoder_context16_iter300: pooled F1 0.153665; settings {"alpha": 0.001, "batch_size": 256, "feature_set": "context_changes", "hidden_layer_sizes": [48, 16, 48], "kind": "autoencoder", "learning_rate_init": 0.001, "max_iter": 300, "max_normal_fit_seconds": 20000}.
  Actual optimizer iterations: [179, 102, 84]. Warnings: []

The wider autoencoder stops without convergence warnings in all folds, but does not improve arousal detection. Thus the earlier weak result is not explained only by the35-iteration cap. The narrow150-iteration model still reaches its cap in one fold.

Best anomaly result here is DBSCAN PCA8/min15 with eps at the70th percentile of fit-neighbor distances, F1 0.230966. This remains far below supervised multiscale boosting. Normal-label filtering makes these semi-supervised detectors. Full predictions stay local; raw data and models are excluded from GitHub.
