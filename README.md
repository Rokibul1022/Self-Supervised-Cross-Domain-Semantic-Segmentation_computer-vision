# STEGO++ Self-Supervised Cross-Domain Semantic Segmentation

## Overview
Content-adaptive semantic segmentation with cross-domain generalization using self-supervised learning.

## Features
- ✅ Variable segments per image (15-25) based on content
- ✅ Multi-domain training: Cityscapes, DeepGlobe, BraTS, COCO
- ✅ Watershed segmentation with learned features
- ✅ Interactive Streamlit demo with YOLO detection

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Run Demo
```bash
streamlit run app/streamlit_app.py
```

### Training
```bash
python training/train.py --epochs 15 --batch_size 8
```

## Project Structure
```
├── app/                    # Streamlit demo
├── checkpoints/            # Trained models
├── datasets/               # Data loaders
├── inference/              # Prediction pipelines
├── models/                 # STEGO architectures
├── training/               # Training scripts
└── utils/                  # Helper functions
```

## Best Model
`checkpoints/stego_final_20260305_082955.pth` - 15 epochs, 68K images

## Key Improvements Over Original STEGO
1. Content-adaptive clustering (variable K)
2. Multi-domain training with domain-specific heads
3. Watershed segmentation for precise boundaries
4. Diversity loss (5.0) to prevent collapse
5. Cross-domain zero-shot transfer
