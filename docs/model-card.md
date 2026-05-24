# CellVision AI Model Card

## Overview

CellVision AI is a deep learning medical image classification project by V. Sharmila. It classifies blood cell microscopy images and supports explainability through Grad-CAM heatmaps.

## Intended Use

This project is intended for education, portfolio presentation, and deep learning experimentation in healthcare computer vision.

It is not intended for clinical diagnosis without medical validation, regulatory review, external testing, and expert oversight.

## Model Architecture

- Transfer learning backbone: EfficientNetB0 by default
- Optional backbones: EfficientNetB3 or ResNet50
- Training strategy: frozen backbone warmup followed by partial fine-tuning
- Output: softmax class probabilities
- Explainability: Grad-CAM heatmap overlay

## Supported Classes

- Neutrophil
- Lymphocyte
- Monocyte
- Eosinophil
- Basophil
- Immature granulocyte
- Platelet
- Erythroblast

## Data Requirements

Expected folder structure:

```text
data/train/
  neutrophil/
  lymphocyte/
  monocyte/
  eosinophil/
  basophil/
  immature_granulocyte/
  platelet/
  erythroblast/
```

## Limitations

- Performance depends on dataset quality, stain variation, microscope settings, and class balance.
- Grad-CAM is explanatory, not proof of clinical correctness.
- External validation is required before any healthcare use.

## Recommended Evaluation

- Accuracy and top-3 accuracy
- Per-class precision, recall, and F1-score
- Confusion matrix
- ROC-AUC where applicable
- Calibration error
- Out-of-distribution testing
