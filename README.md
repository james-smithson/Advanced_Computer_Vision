# MLMI17 Coursework - Advanced Computer Vision

This repository contains implementations for MLMI17 - Advanced Computer Vision coursework on representation learning and generative modeling.

The initial provided code is available at: https://github.com/CambridgeCVCourses/CW1/tree/main.

## Overview

The coursework is divided into two main parts:

### Part 1: Representation Learning and Linear Probing
Explores self-supervised and supervised vision representations using state-of-the-art models:
- **CLIP (Contrastive Language-Image Pretraining)**: Vision-language alignment
- **DINO (Distillation with NO labels)**: Self-supervised learning via knowledge distillation
- **MAE (Masked Autoencoders)**: Self-supervised learning through reconstruction

The code extracts features from these models and trains linear probes for classification tasks on image datasets.

### Part 2: Generative Modeling with Diffusion Transformers
Implements a Diffusion Transformer (DiT) for image generation:
- Conditional and unconditional generation
- Classifier-Free Guidance (CFG)
- Training on small-scale datasets (e.g., MNIST-like data)

## Files

- `DIT.py`: Implementation of the Diffusion Transformer model (based on Meta's DiT).
- `part1.py`: Feature extraction and linear probing experiments.
- `part2.py`: DiT training and generation pipeline.
- `representations.py`: Utilities for feature extraction, dataset creation, and evaluation.
- `utils.py`: Helper functions for debugging, visualization, and data handling.

## Dependencies

- torch
- torchvision
- timm (PyTorch Image Models)
- numpy
- matplotlib
- einops
- scikit-learn (for t-SNE and evaluation)

## Usage

### Part 1
```python
python part1.py
```
This will:
- Create feature extractors for CLIP, DINO, and MAE
- Extract features from training/validation sets
- Train linear probes
- Evaluate performance and visualize results

### Part 2
```python
python part2.py --conditional_generation --cfg
```
Options:
- `--conditional_generation`: Enable class-conditional generation
- `--cfg`: Use Classifier-Free Guidance

The script trains a DiT model for diffusion-based image generation and generates samples.

## Datasets

- Photo dataset for representation learning (training/validation splits)
- Small-scale image dataset for generative modeling (32x32 grayscale images, 10 classes)

## Contributions

Some of the skeleton code was provided to start with. Personal contributions include:
- Training and inference functions in utils.py
- Linear probes training and evaluation
- DDPM forward diffusion process
- DDPM sampling
- Conditional generation
- Classifier-free guidance
