# EIDOLON: JEPA World Model

## One Line
> *JEPA predicts MEANING (0.9988 cosine similarity). MAE copies pixels. +30% advantage.*

## Results

| Model | Semantic Score |
|-------|----------------|
| MAE (Generative) | 69.8% |
| **JEPA (EIDOLON)** | **99.9%** |

![Results](eidolon_results.png)

## How It Works

1. **Observe** - See only 50% of the scene
2. **Encode** - Compress to latent meaning
3. **Predict** - Guess what's in hidden regions
4. **Learn** - Minimize prediction error in latent space

## Run on Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/eidolon-jepa/blob/main/eidolon_fast.ipynb)

## Key Insight

**Low pixel loss ≠ Understanding**

- MAE: 0.0989 loss → 69.8% semantic score
- JEPA: 1.107 loss → 99.9% semantic score

The model with HIGHER pixel loss achieved BETTER understanding.

## Architecture
