# MedForgery: AI-Generated Medical Image Forgery Detection

**Detecting and localizing copy-move, splicing, and GAN-generated forgeries in chest X-rays with self-supervised learning.**

A final-year thesis project (Sichuan University) that combines a **SimCLR-pretrained ResNet-50 encoder** with a **U-Net-style localization decoder** to decide whether a chest X-ray is authentic and, if not, to highlight the tampered region. The project includes the full synthetic dataset pipeline, a three-way ablation study, Grad-CAM explainability, robustness testing, and a Flask web demo.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flask](https://img.shields.io/badge/Flask-demo-000000?logo=flask&logoColor=white)](app/app.py)

---

## Overview

Medical image manipulation is a real threat: a forged nodule or an erased lesion in a radiology scan can change a diagnosis. Most forensic models are trained on natural images and do not transfer well to grayscale medical data, where textures are subtle and annotated forgeries are almost non-existent.

This project addresses both problems:

- **No labeled forgeries available?** A controlled synthetic pipeline generates three forgery families from real chest X-rays — copy-move, splicing, and DCGAN patch insertion — with pixel-accurate masks and histogram matching for realism.
- **No large labeled dataset?** The encoder is first pretrained **self-supervised (SimCLR, NT-Xent)** on unlabeled X-rays, then fine-tuned on the synthetic forgeries.
- **Need to know *where*?** A U-Net decoder predicts a forgery mask, and Grad-CAM shows what drove the classifier's decision.

The result is a single model that classifies **and** localizes tampering, at **99.79% accuracy** and **0.990 Dice** on the held-out test set.

![Forgery types](figures/figure_forgery_types.png)

---

## Highlights

- **ForgeryNet** — shared ResNet-50 encoder, SimCLR projection head (pretraining only), binary classifier, and U-Net skip-connection decoder for pixel-level localization.
- **Two-stage training** — self-supervised contrastive pretraining followed by supervised fine-tuning with a combined **Dice + BCE** loss, encoder freezing, noise augmentation, and F1-optimal threshold search.
- **Three forgery families** — copy-move, splicing, and AI-generated (DCGAN) patches, each with ground-truth masks.
- **Three-way ablation** — SimpleCNN vs. ForgeryNet (no SSL) vs. ForgeryNet + SimCLR, isolating the contribution of localization and self-supervision.
- **Explainability** — Grad-CAM heatmaps and feature-space visualizations.
- **Robustness study** — Gaussian noise, JPEG compression, and Gaussian blur at multiple strengths.
- **Interactive demo** — Flask app with drag-and-drop upload, verdict, confidence, and an overlay heatmap (`app/app.py`).

---

## Results

Evaluated on the held-out split (15,000 images: 5,000 real / 10,000 forged).

| Metric | SimpleCNN | ForgeryNet (no SSL) | **ForgeryNet + SimCLR** |
|---|---:|---:|---:|
| Accuracy | 0.9988 | **0.9999** | 0.9979 |
| Precision | 0.9999 | **1.0000** | 0.9994 |
| Recall | 0.9983 | **0.9999** | 0.9975 |
| F1-score | 0.9991 | **0.9999** | 0.9984 |
| AUROC | 0.9996 | **1.0000** | 0.9996 |
| AUPRC | 0.2859 | **0.4041** | 0.1916 |
| Dice (localization) | 0.3333 | **0.9968** | 0.9903 |
| IoU (localization) | 0.3333 | **0.9941** | 0.9852 |

**Ablation takeaways**

- Adding the U-Net decoder (A → B) raises Dice from **0.333 → 0.997** with no loss in classification — localization is essentially free once the encoder is shared.
- SimCLR pretraining (B → C) keeps classification within noise of the supervised baseline while providing a stronger, transferable initialization; the simple CNN cannot localize at all (Dice = IoU = 1/3, i.e. predicting the full mask).

![Confusion matrix](figures/confusion_matrix.png)
![ROC and PR curves](figures/roc_prc_curves.png)

### Robustness

| Distortion | Accuracy | F1 | AUROC | Dice | IoU |
|---|---:|---:|---:|---:|---:|
| Clean | 0.9979 | 0.9984 | 0.9997 | 0.9903 | 0.9852 |
| Gaussian noise σ=0.05 | 0.7903 | 0.8134 | 0.8968 | 0.8174 | 0.7946 |
| Gaussian noise σ=0.10 | 0.3723 | 0.1122 | 0.5745 | 0.4414 | 0.4234 |
| JPEG quality 75 | 0.9967 | 0.9975 | 0.9992 | 0.9870 | 0.9801 |
| JPEG quality 50 | 0.9907 | 0.9930 | 0.9979 | 0.9764 | 0.9665 |
| Gaussian blur σ=1.5 | 0.9430 | 0.9587 | 0.9789 | 0.9388 | 0.9145 |
| Gaussian blur σ=2.5 | 0.9308 | 0.9502 | 0.9655 | 0.9116 | 0.8776 |

The model is highly resilient to compression and blur but degrades under heavy additive noise — a known limitation of pixel-level forensic cues.

![Robustness](figures/robustness_results.png)

---

## Architecture

```
                 ┌──────────────────────────────┐
  X-ray (1×224×224) ──► │  ResNet-50 encoder (shared)  │
                 └──────────────┬───────────────┘
                                │ 2048-d pooled features
                 ┌──────────────┴───────────────┐
                 │                              │
        ┌────────▼────────┐          ┌──────────▼──────────┐
        │  Classifier FC  │          │  U-Net decoder      │
        │  real / forged  │          │  skip connections   │
        └─────────────────┘          └──────────┬──────────┘
                                                  │ 1×224×224 mask
```

- **Stage 1 — `pretrain.py`:** SimCLR on unlabeled X-rays (two augmented views, NT-Xent loss, temperature 0.07). Only the encoder is kept.
- **Stage 2 — `train.py`:** supervised fine-tuning with `DiceBCELoss`, frozen encoder for the first epochs, noise/brightness augmentation, and threshold optimization on the validation split.

![Training convergence](figures/figure_convergence_curves.png)

---

## Dataset

A synthetic forgery dataset derived from the **NIH Chest X-ray** / **Kaggle Chest X-ray (Pneumonia)** collections.

| Subset | Count | Description |
|---|---:|---|
| `real/` | 5,000 | preprocessed 224×224 grayscale X-rays |
| `fake/` + `masks/` | 5,000 | copy-move and splicing forgeries |
| `fake_ai/` + `masks_ai/` | 5,000 | DCGAN-generated patch insertions |
| `fake_inpaint/` + `masks_inpaint/` | 2,000 | optional inpainting variants |

Every forgery is histogram-matched to its host region so intensity statistics (mean ≈ 119.6, std ≈ 63.7) match real tissue, and each image ships with a binary mask covering ~5–7% of the frame.

Because no public medical dataset provides pixel-level forgery annotations, synthetic generation is the established approach in this field (COVERAGE, CASIAv2, Columbia, NIST). See [`outputs/dataset_analysis/dataset_justification.txt`](outputs/dataset_analysis/dataset_justification.txt) for the full academic rationale.

![Dataset composition](figures/figure_dataset_composition.png)
![Dataset statistics](outputs/dataset_analysis/dataset_statistics.png)

> The dataset (~485 MB) and raw X-rays (~2.4 GB) are **not** stored in this repository. Recreate them with the scripts below, or drop your own `real/`, `fake/`, `fake_ai/` and mask folders into `dataset/`.

---

## Repository structure

```
thesis_project/
├── model.py                     # ForgeryNet: encoder + projection/classifier/decoder heads
├── dataset.py                   # ForgeryDataset, SimCLR augmentations, reproducible splits
├── pretrain.py                  # Stage 1: SimCLR contrastive pretraining
├── train.py                     # Stage 2: supervised fine-tuning (Dice + BCE)
├── compare.py                   # 3-way ablation: SimpleCNN / no-SSL / SimCLR
├── evaluate.py                  # Full evaluation: metrics, robustness, plots
├── evaluate_only.py             # Re-evaluate saved checkpoints
├── simple_cnn.py                # Classifier-only baseline
├── preprocess_and_generate.py   # Copy-move + splicing forgery generation
├── gan_forgery.py               # DCGAN training + AI-forgery insertion
├── generate_inpainting.py       # Inpainting-based forgeries (optional)
├── dataset_analysis.py          # Dataset statistics and justification figures
├── gradcam.py                   # Grad-CAM explanations
├── visualize_features.py        # t-SNE/UMAP feature-space comparison
├── create_figure15_gradcam_authentic.py
├── utils.py                     # Seeding, logging, prediction saving
├── requirements.txt
├── app/
│   └── app.py                   # Flask demo (upload → verdict + heatmap)
├── figures/                     # Thesis figures (architecture, data, curves, Grad-CAM)
└── outputs/                     # Generated at runtime (weights ignored, reports kept)
    ├── comparison/              # Ablation metrics, histories, charts
    ├── dataset_analysis/
    └── evaluation/
```

---

## Getting started

### 1. Install

```bash
git clone https://github.com/farazchy/final-year-thesis.git
cd final-year-thesis
python -m venv .venv
# Windows: .venv\Scripts\activate     |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended for training; inference and the demo also run on CPU.

### 2. Get the data and weights

Datasets and checkpoints are excluded from Git (they exceed GitHub's file limits). The trained checkpoints are published in the [**v1.0 weights release**](https://github.com/farazchy/final-year-thesis/releases/tag/v1.0-weights):

| Release asset | Put it at |
|---|---|
| `forgerynet_simclr_best_model.pt` | `outputs/comparison/forgerynet_simclr/best_model.pt` |
| `forgerynet_nossl_best_model.pt` | `outputs/comparison/forgerynet_no_ssl/best_model.pt` |
| `simplecnn_best_model.pt` | `outputs/comparison/simple_cnn/best_model.pt` |
| `simclr_encoder.pt` | `outputs/pretrained_encoder.pt` |
| `simclr_encoder_final.pt` | `outputs/pretrained_encoder_final.pt` |
| `dcgan_patch_generator.pt` | `dataset/gan_outputs/patch_generator.pt` |

For example:

```bash
mkdir -p outputs/comparison/forgerynet_simclr
curl -L -o outputs/comparison/forgerynet_simclr/best_model.pt \
  https://github.com/farazchy/final-year-thesis/releases/download/v1.0-weights/forgerynet_simclr_best_model.pt
```

Otherwise, regenerate the dataset from raw X-rays:

```bash
python preprocess_and_generate.py --input_dir raw_dataset --output_dir dataset --num_images 5000
python gan_forgery.py --real_dir dataset/real --output_dir dataset --num_forgeries 5000
python dataset_analysis.py --data_dir dataset
```

or place your own files in `dataset/real`, `dataset/fake`, `dataset/masks`, `dataset/fake_ai`, `dataset/masks_ai`.

### 3. Train from scratch

```bash
# Stage 1 — self-supervised pretraining on unlabeled X-rays
python pretrain.py --data_dir dataset --epochs 50 --batch_size 32

# Stage 2 — supervised fine-tuning
python train.py --data_dir dataset \
                --pretrained outputs/pretrained_encoder.pt \
                --epochs 20 --batch_size 8 --seg_weight 0.5

# 3-way ablation study
python compare.py --data_dir dataset --epochs 20
```

### 4. Evaluate

```bash
python evaluate.py --data_dir dataset \
                   --model_path outputs/comparison/forgerynet_simclr/best_model.pt
```

Writes accuracy/precision/recall/F1/AUROC/AUPRC/Dice/IoU, a confusion matrix, ROC/PR curves, and a noise/JPEG/blur robustness table to `outputs/evaluation/`.

### 5. Explain and demo

```bash
python gradcam.py --data_dir dataset \
                  --model_path outputs/comparison/forgerynet_simclr/best_model.pt \
                  --num_samples 12

python app/app.py            # http://localhost:5000
```

![Grad-CAM](figures/gradcam_thesis_figure.png)
![Predictions](figures/prediction_grid.png)

---

## Tech stack

PyTorch · torchvision · OpenCV · NumPy · Matplotlib · Flask · scikit-learn-style metrics implemented from scratch

---

## Limitations & future work

- Heavy additive Gaussian noise (σ ≥ 0.1) breaks the model; noise-aware training and denoising front-ends are natural next steps.
- Forgeries are synthetic; validation on genuinely manipulated clinical scans is needed before any deployment.
- The classifier is binary (authentic vs. forged); multi-class forgery-type attribution and cross-modality transfer (CT/MRI) remain open.

---

## Author

**A M Azizul Hassan Chy**
Sichuan University

Thesis: *AI-Generated Medical Image Forgery Detection Using Self-Supervised Learning*

## Acknowledgements

NIH Chest X-ray and Kaggle Chest X-ray (Pneumonia) datasets, the SimCLR and Grad-CAM authors, and the open-source PyTorch ecosystem.
