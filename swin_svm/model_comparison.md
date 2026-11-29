# Development model comparison

Each neural-network checkpoint was chosen using validation ROC-AUC; each threshold maximizes F1 on the same 462 validation images. Threshold-selected metrics are optimistic and repeated model comparison also uses this validation set. No holdout was used. Matching archive, train and validation SHA-256 hashes were verified for the neural-network checkpoints. Patient independence and clinical labels are not verified.

| Model | Best epoch | AUC | Threshold | F1 | Sensitivity (class 1) | Specificity (class 0) | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| CNN unweighted | 23 | 0.78962 | 0.55923 | 0.67494 | 0.76404 | 0.68662 | [[195,89],[42,136]] |
| CNN weighted | 23 | 0.78701 | 0.52931 | 0.67377 | 0.88764 | 0.53169 | [[151,133],[20,158]] |
| ResNet50 head | 8 | 0.78396 | 0.52925 | 0.66837 | 0.73596 | 0.70775 | [[201,83],[47,131]] |
| ResNet50 partial | 2 | 0.80589 | 0.47013 | 0.69524 | 0.82022 | 0.66197 | [[188,96],[32,146]] |
| Swin + logistic regression | N/A | 0.76515 | -0.60242 | 0.65174 | 0.73596 | 0.67254 | [[191,93],[47,131]] |
| Swin + linear SVM | N/A | 0.75433 | -1.19065 | 0.63913 | 0.82584 | 0.52465 | [[149,135],[31,147]] |
| Swin + RBF SVM | N/A | 0.78339 | -0.62452 | 0.67094 | 0.88202 | 0.53169 | [[151,133],[21,157]] |
| EfficientNet head | 6 | 0.77039 | 0.50604 | 0.66667 | 0.72472 | 0.71831 | [[204,80],[49,129]] |
| EfficientNet partial | 6 | 0.78640 | 0.54370 | 0.67036 | 0.67978 | 0.78169 | [[222,62],[57,121]] |
| ViT + logistic regression | N/A | 0.79744 | -1.39631 | 0.68822 | 0.83708 | 0.62676 | [[178,106],[29,149]] |
| ViT + linear SVM | N/A | 0.76672 | -1.20475 | 0.66059 | 0.81461 | 0.59155 | [[168,116],[33,145]] |
| ViT + RBF SVM | N/A | 0.80497 | -0.30376 | 0.70149 | 0.79213 | 0.70775 | [[201,83],[37,141]] |

Head-only stopped at epoch 13, and partial stopped at epoch 7: both have five epochs after their best AUC, consistent with the configured patience of five. AUC values alone do not establish superiority or clinical generalization.

Swin thresholds are uncalibrated decision scores, not probabilities. The saved trusted classifier artifacts were reloaded and their validation AUC, F1 and confusion matrices reproduced from the verified feature cache. Swin hyperparameters were selected with grouped training CV.

EfficientNet checkpoint epoch 6 was selected by AUC in both modes and both stopped at epoch 11. ViT artifacts and validation predictions were independently rechecked. ViT thresholds are uncalibrated decision scores. These are selected-checkpoint results, not the maximum accuracy observed across epochs.
