# Journal Entry 03 — Model Architecture & Phase 1 Training
**Date:** Week 3  
**Course:** ITAI 1378 | **Author:** Jemima Egwurube

## What I Did
Loaded EfficientNet-B0 with ImageNet pre-trained weights via torchvision (`EfficientNet_B0_Weights.IMAGENET1K_V1`). Replaced the classifier head — the original 1000-class linear layer swapped for `Dropout(0.3) → Linear(1280, 101)` to match Food-101's 101 classes. Froze the backbone and ran Phase 1 for 5 epochs with Adam (lr=1e-3) and CosineAnnealingLR.

Note: Kaggle API credentials weren't available in Colab secrets, so the torchvision Food101 fallback activated automatically — 75,750 training images, 25,250 validation, 101 classes.

## Why EfficientNet-B0?
EfficientNet-B0 achieves strong ImageNet accuracy at a fraction of the compute cost of ResNet-50 or VGG16. Its compound scaling (jointly tuning depth, width, resolution) makes it efficient on Colab's T4 GPU. ~5.3M trainable parameters vs ResNet-50's ~25M means faster iteration and inference well under the 2-second target.

## Two-Phase Fine-Tuning Strategy
- **Phase 1 (frozen backbone):** Only the new classifier head trains. This prevents the dataset from catastrophically overwriting ImageNet features before the head has stabilized.
- **Phase 2 (full fine-tune):** All layers unfreeze at a much lower LR (1e-4) so the backbone adapts to food textures without destroying learned representations.

## Phase 1 Results (Actual)

| Epoch | Train Acc | Val Acc | LR |
|-------|-----------|---------|-----|
| 1 | 0.3591 | 0.5305 | 0.000905 |
| 2 | 0.4272 | 0.5656 | 0.000655 |
| 3 | 0.4495 | 0.5790 | 0.000345 |
| 4 | 0.4631 | 0.5821 | 0.000095 |
| 5 | 0.4714 | 0.5837 | 0.000000 |

Phase 1 plateaued at **58.37% val accuracy**. This is expected — with 101 classes and a frozen backbone, the head can only do so much. The backbone needs to adapt to food-specific visual features to go higher.

## Challenges
Label smoothing (`label_smoothing=0.1` in CrossEntropyLoss) was important for calibration. Without it, the model outputs near-100% softmax confidence even on wrong predictions, which makes the top-3 fallback effectively useless.

## Next Steps
Unfreeze backbone and run Phase 2 with lr=1e-4. Target: ≥85% top-1 accuracy.
