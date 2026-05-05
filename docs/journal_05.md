# Journal Entry 05 — Inference Pipeline & Edge Case Testing
**Date:** Week 5  
**Course:** ITAI 1378 | **Author:** Jemima Egwurube

## What I Did
Implemented `predict()` — single-image inference returning top-3 classes with softmax confidence scores joined with nutrition data. Built `show_prediction()` which renders a two-panel matplotlib figure: original image on the left, nutrition table on the right. Ran the full eval pass and extracted per-class performance from the classification report.

## Per-Class Highlights (from actual classification report)

**Best performers (F1 ≥ 0.90):**
- bibimbap: 0.949 — distinct bowl presentation with colorful toppings, very recognizable
- cannoli: 0.933 — unique tubular shape, consistent visual pattern
- churros: 0.928 — elongated fried dough, clear silhouette
- creme_brulee: 0.907 — distinctive caramelized top in a ramekin

**Hardest classes (F1 < 0.77):**
- apple_pie: 0.684 — confused with bread_pudding and chocolate_cake (all brown baked dishes in dishes)
- bread_pudding: 0.708 — visually similar to other brown baked goods
- chocolate_mousse: 0.722 — similar to other dark chocolate desserts
- ceviche: 0.769 — raw fish presentation overlaps with carpaccio

## Why bibimbap is easy and apple_pie is hard
Bibimbap has a distinctive visual signature: a stone bowl, geometric color arrangement (green, red, yellow, orange), with a fried egg on top. The model doesn't need to "know" what bibimbap is — it just learns to detect that particular color/texture pattern. Apple pie, by contrast, is a brown baked disc in a dish that looks almost identical to bread pudding, peach cobbler, or a chocolate tart at 224×224 resolution. The category confusion is inherent to the visual similarity.

## What I Learned
`torch.no_grad()` is essential during inference — it disables gradient computation and reduces memory by ~50%. Always pair with `.eval()` mode, which disables dropout and uses running batch norm statistics instead of batch statistics. Both together are required for correct, efficient inference.

Top-3 accuracy is meaningfully higher than top-1. For a calorie-tracking app, offering three options for user confirmation makes the system much more reliable in practice — especially for visually similar classes like the brown-baked-good cluster.

## Next Steps
Final confusion matrix, per-class accuracy chart, results summary, and demo recording.
