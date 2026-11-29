# CNN comparison: validation-only F1 threshold selection

Both checkpoints are epoch 23, selected by validation ROC-AUC, and have matching train, validation and archive hashes. Thresholds maximize F1 on the same 462 validation images; both selection and metrics are optimistic. No holdout was used. The 0.5 decision threshold is not used for this comparison.

| Model | AUC | F1 threshold | F1 | Sensitivity (class 1) | Specificity (class 0) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| Unweighted | 0.78962 | 0.55923 | 0.67494 | 0.76404 | 0.68662 | [[195,89],[42,136]] |
| Weighted | 0.78701 | 0.52931 | 0.67377 | 0.88764 | 0.53169 | [[151,133],[20,158]] |

The weighted result trades specificity for sensitivity at these selected thresholds. This single validation set does not establish a statistically reliable superiority or clinical benefit. Class labels and patient independence remain unverified.
