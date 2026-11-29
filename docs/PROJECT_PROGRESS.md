# Project Progress Report

## Current status

This project has established a reproducible development workflow for thyroid ultrasound image classification and a local-only testing application. The local inventory reports 3,115 original images, of which 3,079 were eligible after validation. Development used 462 validation images and produced 8,778 stored validation predictions across model evaluations.

## Completed work

- Dataset recovery, validation, manifesting, duplicate checks, and grouped split preparation.
- Eight algorithm or architecture variants and 19 trained/evaluated configurations.
- CNN, ResNet50, EfficientNet-B0, Swin Transformer + classifier, ViT + classifier, and feature-fusion experiments.
- Four hybrid fusion configurations: ViT + Swin, ResNet + ViT, ResNet + Swin, and ResNet + ViT + Swin.
- A local web and batch-testing interface that binds to \`127.0.0.1\` and does not transmit uploads.

## Best current development result

The strongest recorded validation accuracy is **77.27%** for ResNet + ViT fusion. The strongest recorded validation ROC-AUC is **0.8165** for ResNet + ViT + Swin fusion. These are validation-only development figures, not independent test performance.

## Evaluation note

The validation set was reused for model comparison and decision-threshold selection. Labels and patient-level independence still require verification, so reported validation metrics are potentially optimistic. No claim of clinical performance or independent test accuracy should be made from these results.

## Next milestones

1. Freeze preprocessing, model, and threshold without further validation-driven tuning.
2. Obtain and protect a truly independent patient-level holdout or external cohort.
3. Evaluate once on that cohort with confidence intervals and patient-level aggregation where possible.
4. Document provenance, label definitions, ethical approvals, and intended-use limitations before clinical interpretation.
