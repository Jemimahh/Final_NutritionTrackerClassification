# Journal Entry 02 — Data Pipeline & Augmentation Design
**Date:** Week 2  
**Course:** ITAI 1378 | **Author:** Jemima Egwurube

## What I Did
Built the full data pipeline: `transforms.Compose` for both train and validation paths, `ImageFolder` dataset loading, and `DataLoader` with batch size 32. Added data augmentation for training: `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`, and `RandomRotation(15)`. Used ImageNet normalization stats (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) since EfficientNet-B0 was pre-trained on ImageNet.

## What I Learned
Augmentation is applied *only* to training data — the validation set uses a clean `Resize → CenterCrop → Normalize` pipeline. This is because augmentation is a regularization technique that simulates variability; we want to evaluate on clean data to measure real performance. I also learned that `pin_memory=True` in DataLoader speeds up CPU→GPU transfers.

## Design Decision: Why ImageNet Normalization?
EfficientNet-B0's pre-trained weights learned to expect input pixels normalized with ImageNet stats. Applying the same normalization at inference ensures the model sees data in the distribution it was trained on, which is essential for transfer learning to work.

## Challenges
The dataset folder structure was inconsistent — some downloads unzip with a `train/test` split and others are flat. I wrote auto-detection logic that checks for split folders and falls back to an 80/20 `random_split` if none exist.

## Next Steps
Load EfficientNet-B0 and replace the classifier head for 20-class output.
