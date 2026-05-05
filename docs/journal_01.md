# Journal Entry 01 — Project Setup & Dataset Exploration
**Date:** Week 1  
**Course:** ITAI 1378 | **Author:** Jemima Egwurube

## What I Did
Set up the Google Colab environment and downloaded the Kaggle Food Image Classification Dataset (harishkumardatalab). Verified the dataset structure — 20 food categories with approximately 1,000 images each, organized in a flat class-folder format. Wrote a quick exploration script to count images per class and visualize a random 8-image grid.

## What I Learned
The dataset has a slight class imbalance — some categories have closer to 750 images while others have over 1,000. I also noticed that some images are very similar (multiple angles of the same dish), which could affect model generalization. Understanding your data before touching any model code is critical — garbage in, garbage out.

## Challenges
Kaggle's API authentication inside Colab required uploading kaggle.json manually and setting the correct file permissions (`chmod 600`). I added a try/except fallback to torchvision's built-in Food101 dataset so the notebook still runs without Kaggle credentials.

## Next Steps
Build the data pipeline with proper train/val transforms and DataLoaders. Research EfficientNet-B0's expected input format (ImageNet normalization).
