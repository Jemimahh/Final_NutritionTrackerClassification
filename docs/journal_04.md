# Journal Entry 04 — Full Fine-Tuning & Hyperparameter Tuning
**Date:** Week 4  
**Course:** ITAI 1378 | **Author:** Jemima Egwurube

## What I Did
Unfroze all backbone layers and ran Phase 2 for 10 epochs with Adam (lr=1e-4, weight_decay=1e-4) and CosineAnnealingLR (eta_min=1e-6). Tracked best weights and saved a checkpoint whenever val accuracy improved. Also built the nutrition lookup table — a Python dict mapping each class name to calorie, protein, carbs, and fat data sourced from USDA FoodData Central estimates.

## Phase 2 Results (Actual)

| Epoch | Train Acc | Val Acc |
|-------|-----------|---------|
| 1  | 0.6248 | 0.7814 |
| 2  | 0.7173 | 0.8143 |
| 3  | 0.7625 | 0.8332 |
| 4  | 0.7950 | 0.8419 |
| 5  | 0.8217 | 0.8492 |
| 6  | 0.8417 | 0.8553 |
| 7  | 0.8574 | 0.8583 |
| 8  | 0.8704 | 0.8584 |
| 9  | 0.8803 | 0.8591 |
| 10 | 0.8841 | **0.8627** |

**Final best val accuracy: 86.27% ✅ (target: ≥85%)**

The jump from 58.37% (Phase 1) to 78.14% (Phase 2, epoch 1) is dramatic — this is the backbone unlocking. Food classification is highly visual (textures, colors, plating style) and ImageNet features needed to adapt to that domain specifically.

## What I Learned: Why Lower LR Matters
At lr=1e-3 (Phase 1 rate), the backbone weights shift too aggressively — val accuracy actually drops, which is catastrophic forgetting. At lr=1e-4, the model preserves ImageNet features while gradually specializing for food. The 10× LR reduction between phases is a standard transfer learning pattern, not a guess.

## Nutrition Lookup Design
Implemented `get_nutrition(class_name)` as a static dict lookup with key normalization (lowercase + underscore replacement). Chose static dict over an API call because: (1) zero inference latency, (2) no external dependency, (3) reproducible results. Values are approximations and would need a verified database in a production context.

## Challenges
Val accuracy plateaued between epochs 7–9 (0.8583 → 0.8584 → 0.8591), suggesting the model was near its limit for this architecture and dataset size. Adding more epochs wouldn't help much; EfficientNet-B3 or test-time augmentation would be the next lever.

## Next Steps
Build inference function with top-3 output, generate confusion matrix, run edge case tests.
