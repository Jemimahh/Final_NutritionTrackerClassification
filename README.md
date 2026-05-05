# 🍽️ NutritionTracker Food Classifier

**Course:** ITAI 1378 | **Author:** Jemima Egwurube | **Term:** Spring 2026  
**GitHub:** [Final_NutritionTrackerClassification](https://github.com/Jemimahh/Final_NutritionTrackerClassification)

---

## Project Overview

A photo-based food classification system that identifies a food item from a single image and returns its name plus estimated nutritional information (calories, protein, carbs, fat). Built with EfficientNet-B0 fine-tuned on Food-101 (101 classes).

**Pipeline:**
```
Photo input → Resize & Normalize (224×224) → EfficientNet-B0 → Top-3 Predictions → Nutrition Lookup → Result
```

---

## Demo Video

> 📹 [Food Classification Demo](https://drive.google.com/file/d/1zBejpnZ3gtreguTwUpYm9bQ9t45ttkNS/view?usp=drive_link)

---

## Results

| Metric | Target | Achieved |
|--------|--------|----------|
| Top-1 Accuracy | ≥ 85% | **86.27% ✅** |
| Inference Speed | < 2 sec | ~0.3 sec (T4 GPU) ✅ |
| Train Samples | — | 75,750 |
| Val Samples | — | 25,250 |
| Classes | 20 (proposed) | 101 (Food-101 full) |

### Training History

| Phase | Epochs | Val Acc (start → end) |
|-------|--------|-----------------------|
| Phase 1 — frozen backbone | 5 | 53.05% → 58.37% |
| Phase 2 — full fine-tune | 10 | 78.14% → **86.27%** |

### Top Performing Classes (F1)
| Class | F1 |
|-------|----|
| bibimbap | 0.949 |
| cannoli | 0.933 |
| churros | 0.928 |
| creme_brulee | 0.907 |

### Hardest Classes (F1)
| Class | F1 | Reason |
|-------|----|--------|
| apple_pie | 0.684 | Confused with bread_pudding — brown baked goods cluster |
| bread_pudding | 0.708 | Visually similar to other baked dishes |
| chocolate_mousse | 0.722 | Similar to other dark chocolate desserts |

See `results/` for full outputs:
- `training_curves.png`
- `confusion_matrix.png`
- `per_class_accuracy.png`
- `classification_report.txt`
- `per_class_results.csv`
- `inference_example.png`
- `efficientnet_b0_food.pth`

---

## Dataset

**Source:** torchvision `datasets.Food101` (auto-downloaded)  
**Fallback from:** [harishkumardatalab/food-image-classification-dataset](https://www.kaggle.com/datasets/harishkumardatalab/food-image-classification-dataset)  
**Split:** 75,750 train / 25,250 val | 101 classes

---

## Model

**Architecture:** EfficientNet-B0 (ImageNet pre-trained) → `Dropout(0.3) → Linear(1280, 101)`  
**Framework:** PyTorch + torchvision  

**Training:**
- Phase 1 (5 epochs): frozen backbone, head-only, Adam lr=1e-3, CosineAnnealingLR
- Phase 2 (10 epochs): full fine-tune, Adam lr=1e-4 weight_decay=1e-4, CosineAnnealingLR eta_min=1e-6
- Loss: CrossEntropyLoss with label_smoothing=0.1

---

## Project Structure

```
Final_NutritionTrackerClassification/
├── notebooks/
│   └── food_classifier.ipynb   ← main training & inference notebook
├── src/
│   └── nutrition_lookup.csv    ← calorie/macro table (20 key classes)
├── docs/
│   ├── journal_01.md           ← setup & dataset exploration
│   ├── journal_02.md           ← data pipeline & augmentation
│   ├── journal_03.md           ← model architecture & phase 1 training
│   ├── journal_04.md           ← full fine-tuning & results
│   ├── journal_05.md           ← inference pipeline & per-class analysis
│   └── journal_06.md           ← final evaluation & reflection
├── results/                    ← plots, CSVs, model checkpoint (after running)
└── README.md
```

---

## How to Run

1. Open `notebooks/food_classifier.ipynb` in Google Colab
2. Set runtime to **GPU (T4)**
3. Run all cells — Food-101 downloads automatically (~5GB), no Kaggle key needed
4. Final cell downloads `results.zip` — extract into `results/`

---

## Requirements

Installed automatically in the notebook:
```
torch  torchvision  scikit-learn  matplotlib  seaborn  pandas  Pillow
```

---

## References

- EfficientNet: Tan & Le, 2019 — https://arxiv.org/abs/1905.11946
- Food-101: Bossard et al., 2014 — https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
- torchvision models: https://pytorch.org/vision/stable/models/efficientnet.html
- Nutrition values: USDA FoodData Central estimates
