# Journal Entry 06 — Final Evaluation & Reflection
**Date:** Week 6  
**Course:** ITAI 1378 | **Author:** Jemima Egwurube

## What I Did
Generated full evaluation outputs: confusion matrix (101×101), per-class accuracy bar chart, classification report (precision/recall/F1 per class). Packaged all results into `results.zip`. Recorded demo video.

## Final Metrics

| Metric | Target | Achieved |
|--------|--------|----------|
| Top-1 Accuracy | ≥ 85% | **86.27% ✅** |
| Inference Speed | < 2 sec | ~0.3 sec (T4 GPU) ✅ |
| Classes | 20 (proposed) | 101 (Food-101 full) ✅ |
| Train samples | — | 75,750 |
| Val samples | — | 25,250 |

## Training Summary

| Phase | Epochs | Starting Val Acc | Final Val Acc |
|-------|--------|-----------------|---------------|
| Phase 1 (frozen backbone) | 5 | 53.05% | 58.37% |
| Phase 2 (full fine-tune) | 10 | 78.14% | **86.27%** |

## Hardest Classification Groups
1. **Brown baked goods cluster:** apple_pie (F1 0.684), bread_pudding (0.708), chocolate_cake (0.765), chocolate_mousse (0.722) — all share similar color profile and shape at 224×224
2. **Raw protein presentations:** ceviche (0.769), beef_carpaccio (0.910), beef_tartare (0.822) — ceviche is harder since it's served in a bowl vs carpaccio/tartare which are plated differently

## What Worked Well
- Two-phase fine-tuning was the single biggest factor — val acc jumped from 58% to 78% the moment the backbone unfroze
- Label smoothing improved calibration without hurting accuracy
- CosineAnnealingLR gave smooth convergence across both phases without manual tuning
- The torchvision fallback worked seamlessly when Kaggle credentials weren't available

## What I Would Do Differently
- **Use EfficientNet-B3 or B4** — B0 is efficient but B3 typically gains 3–5% on food datasets with acceptable compute cost
- **Test-time augmentation (TTA)** — averaging predictions over 5 augmented crops per image has been shown to improve food classification accuracy by 1–2%
- **Targeted data for hard classes** — apple_pie and bread_pudding would benefit from more training samples or hard-negative mining
- **Gradio demo** — a proper interactive web interface would be more compelling for demo and real-world use than matplotlib panels

## Broader Reflection
The most important lesson from this project was that model performance is mostly a data and architecture problem, not a training loop problem. The 28% accuracy jump between Phase 1 and Phase 2 came entirely from unfreezing the backbone — the code barely changed. Understanding *why* that works (feature specialization vs catastrophic forgetting) is more valuable than knowing which optimizer flags to set. The nutrition lookup component also forced me to think about the full pipeline: a classifier that can't surface actionable output (macros, serving size) is only half a product.
