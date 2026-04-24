# Stanford Dogs — CNN Image Classification (PyTorch)

Fine-tuning **ResNet34** (pretrained on ImageNet) for dog breed classification on a subset of the Stanford Dogs dataset.

## Overview

| | |
|---|---|
| **Dataset** | Stanford Dogs — tiny subset (998 images, 120 breeds) |
| **Model** | ResNet34 fine-tuned (PyTorch) |
| **Epochs** | 10 |
| **Batch Size** | 32 |
| **Optimizer** | SGD + momentum=0.9 |
| **Learning Rate** | 0.001 → 0.0001 (StepLR) |

## Results

| Split | Samples | Accuracy |
|---|---|---|
| Train | 748 | 10.70% |
| Validation | 37 | 0.00% |
| **Test** | **213** | **15.02%** |

> Random baseline (1/120 classes) = **0.83%** — model achieves **18× better than random** despite only ~6 images per breed on average.

## Model Architecture

```
ResNet34 (pretrained on ImageNet)
  → Freeze none (full fine-tuning)
  → Linear(512, 256)
  → ReLU
  → Dropout(0.5)
  → Linear(256, 120)
  → CrossEntropyLoss
```

## Output Files

- `training_history.png` — Loss and accuracy curves
- `sample_predictions.png` — Sample predictions (green = correct, red = wrong)
- `incorrect_predictions.png` — Misclassified examples
- `training_history.csv` — Per-epoch metrics
- `experiment_summary.txt` — Full experiment report

## Requirements

```bash
pip install torch torchvision pandas matplotlib pillow
```

## Dataset Setup

Download [Stanford Dogs Dataset](http://vision.stanford.edu/aditya86/ImageNetDogs/) and place images in:
```
train/
└── <image_id>.jpg   (998 images)
labels.csv           (id, breed, label)
```

## Run

```bash
python main.py
```

The script automatically organises images into `dog_breed_data/train/valid/test/` by breed on first run.
