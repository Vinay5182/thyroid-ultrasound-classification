# Thyroid Ultrasound Image Classification Using Deep Learning, Transformers and Hybrid Feature Fusion

> **Research project — not a diagnostic device.** Predictions and metrics are exploratory academic results only; do not use them for clinical decisions.

## Overview

This project investigates binary classification of thyroid ultrasound images using convolutional neural networks, pretrained vision transformers, classical classifiers on frozen features, and hybrid feature fusion. A functional local web and batch-testing application supports inference with trusted local artifacts.

## Problem statement and objectives

Thyroid ultrasound interpretation depends on image quality, acquisition protocol, and clinical context. The project evaluates whether deep-learning and transformer features can support exploratory binary classification; it does not replace expert assessment, pathology, or clinical workflows.

Objectives:

- Compare CNN, ResNet50, EfficientNet-B0, Swin Transformer, and Vision Transformer approaches.
- Evaluate classical classifiers on frozen transformer features.
- Test hybrid feature fusion across pretrained encoders.
- Maintain reproducible preprocessing, grouped development splits, and experiment provenance.
- Provide local single-image and batch inference for approved artifacts.

## Dataset summary

- Original images inventoried: **3,115**
- Eligible images after validation: **3,079**
- Development validation images: **462**
- Validation predictions recorded across evaluations: **8,778**
- Raw images, manifests, splits, and holdout material are deliberately excluded from Git.

The archive and manifests remain local-only. Do not publish them without authorization, de-identification, and ethics/privacy review.

## Algorithms and hybrid architecture

Eight algorithm/architecture variants were explored: baseline CNN; ResNet50 transfer learning; EfficientNet-B0 transfer learning; Swin frozen features with logistic regression, linear SVM, or RBF SVM; ViT frozen features with classifiers; and hybrid feature fusion.

For fusion, frozen encoder features are concatenated and passed through a fitted scikit-learn pipeline and either logistic regression or RBF SVM. Swin and ViT each contribute 768 features; ResNet50 contributes 2,048. Hybrid combinations are ViT + Swin (1,536), ResNet + ViT (2,816), ResNet + Swin (2,816), and ResNet + ViT + Swin (3,584).

## Results — validation only

**77.27% is validation accuracy, not independent test accuracy.** The validation data was reused for checkpoint selection, model comparison, and threshold selection. Values may be optimistic and do not establish clinical performance or generalization.

| # | Configuration | Validation accuracy | Validation ROC-AUC |
|---:|---|---:|---:|
| 1 | CNN, unweighted | 71.65% | 0.7896 |
| 2 | CNN, weighted | 66.88% | 0.7870 |
| 3 | ResNet50, head-only | 71.86% | 0.7840 |
| 4 | ResNet50, partial fine-tuning | 72.29% | 0.8059 |
| 5 | EfficientNet-B0, head-only | 72.08% | 0.7704 |
| 6 | EfficientNet-B0, partial fine-tuning | 74.24% | 0.7864 |
| 7 | Swin + logistic regression | 69.70% | 0.7652 |
| 8 | Swin + linear SVM | 64.07% | 0.7543 |
| 9 | Swin + RBF SVM | 66.67% | 0.7834 |
| 10 | ViT + logistic regression | 70.78% | 0.7974 |
| 11 | ViT + linear SVM | 67.75% | 0.7667 |
| 12 | ViT + RBF SVM | 74.03% | 0.8050 |
| 13 | ViT frozen features (fusion pipeline) | 72.29% | 0.8031 |
| 14 | Swin frozen features (fusion pipeline) | 66.67% | 0.7859 |
| 15 | ResNet50 frozen features (fusion pipeline) | 72.29% | 0.7832 |
| 16 | ViT + Swin fusion | 74.24% | 0.8069 |
| 17 | ResNet50 + ViT fusion | **77.27%** | 0.8162 |
| 18 | ResNet50 + Swin fusion | 74.46% | 0.8084 |
| 19 | ResNet50 + ViT + Swin fusion | 76.41% | **0.8165** |

## Repository layout

\`\`\`text
baseline_cnn/        CNN training code, configurations, and metric summaries
data_preparation/    Split and preprocessing code (private CSV artifacts excluded)
efficientnet/        EfficientNet-B0 training code and configurations
fusion/              Feature extraction and hybrid fusion code
model_testing/       Local web and batch-testing application
resnet50/            ResNet50 training code and configurations
swin_svm/            Swin feature pipeline and classifier code
vit_svm/             ViT feature pipeline and classifier code
docs/                 Progress documentation
\`\`\`

## Installation

Python 3.11+ is recommended. Create an isolated environment and install the non-PyTorch dependencies:

\`\`\`powershell
py -m venv .venv-thyroid
.\\.venv-thyroid\\Scripts\\Activate.ps1
pip install -r requirements.txt
\`\`\`

### PyTorch: CPU or CUDA

Install PyTorch and torchvision separately using the official [PyTorch selector](https://pytorch.org/get-started/locally/) so the command matches your CPU or CUDA driver setup.

The recorded environment used \`torch==2.8.0+cu126\` and \`torchvision==0.23.0+cu126\`. CUDA support and driver compatibility vary; do not copy that build string blindly. For CPU-only operation, select the CPU command from the official selector.

## Hardware guidance

- **CPU:** 64-bit processor and 16 GB RAM recommended; transformer extraction may be slow.
- **GPU:** NVIDIA CUDA-capable GPU recommended for training and transformer feature extraction.
- **Storage:** allow local space for the private archive, downloaded pretrained weights, feature arrays, and checkpoints. These are intentionally not tracked.

## Required local artifacts

Training requires private, local-only artifacts that are excluded from Git:

- \`archive.zip\` containing the ultrasound images
- Split/manifests under \`data_preparation/v1/\`
- Downloaded torchvision pretrained weights in the local torch cache

The testing app also requires approved local \`.pt\` checkpoints and \`.joblib\` classifiers in their expected \`runs/\` locations. Never load serialized artifacts from untrusted sources: they can execute code during loading.

## Training commands

Run these from the project root only after supplying the authorized local data artifacts:

\`\`\`powershell
.\\.venv-thyroid\\Scripts\\python data_preparation\\v1\\prepare.py
.\\.venv-thyroid\\Scripts\\python baseline_cnn\\v1\\train.py --config baseline_cnn\\v1\\config.json
.\\.venv-thyroid\\Scripts\\python resnet50\\v1\\train.py --config resnet50\\v1\\config.json
.\\.venv-thyroid\\Scripts\\python efficientnet\\v1\\train.py --config efficientnet\\v1\\config.json
.\\.venv-thyroid\\Scripts\\python swin_svm\\v1\\pipeline.py extract --run swin_v2
.\\.venv-thyroid\\Scripts\\python swin_svm\\v1\\pipeline.py fit --run swin_v2
.\\.venv-thyroid\\Scripts\\python fusion\\v1\\extract_resnet.py --run resnet_v2
.\\.venv-thyroid\\Scripts\\python fusion\\v1\\train_fusion.py --run fusion_v2
\`\`\`

Use new run names; do not overwrite existing artifacts or access reserved holdout images while tuning.

## Local testing application

Start the loopback-only web app:

\`\`\`powershell
.\\.venv-thyroid\\Scripts\\python model_testing\\app.py
\`\`\`

Open \`http://127.0.0.1:8765\`. The app does not persist uploads or transmit them externally.

### Batch testing

\`\`\`powershell
.\\.venv-thyroid\\Scripts\\python model_testing\\app.py --batch \"C:\\path\\to\\images\" --model \"Unweighted CNN\" --output \"C:\\path\\to\\new_predictions.csv\"
\`\`\`

Omit \`--model\` to compare all configured models. Use \`--device cpu\` to force CPU execution. An optional \`--labels \"C:\\path\\to\\labels.csv\"\` enables local batch metrics; labels and output CSVs should remain outside Git.

## Limitations and future improvement

- No independent test accuracy is reported; all results above are validation-only.
- Patient-level independence, label provenance, and clinical validity remain unverified.
- Threshold selection, model comparison, and checkpoint selection reused the validation set.
- A fresh clone cannot train or infer without separately approved private artifacts.

Next steps: freeze the protocol; evaluate once on a truly independent patient-level cohort; use nested grouped CV; verify provenance and labels; calibrate probabilities; report confidence intervals; and test pre-specified augmentation, domain adaptation, or ensembles.

## Team contribution workflow

1. Work on a feature branch; do not commit raw images, manifests, checkpoints, features, prediction exports, or secrets.
2. Keep changes scoped and document non-sensitive reproducibility details.
3. Validate relevant code locally with private data kept outside Git.
4. Record validation caveats; do not tune on or publish reserved holdout results.
5. Open a pull request describing source changes, needed local artifacts, and validation status.

See [docs/PROJECT_PROGRESS.md](docs/PROJECT_PROGRESS.md) for the current status.
