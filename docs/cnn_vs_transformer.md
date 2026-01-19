# CNN vs Vision Transformer: A Deep Dive

## Introduction

This document provides a theoretical and practical comparison between Convolutional Neural Networks (CNNs) and Vision Transformers (ViT), the two dominant architectures in modern Computer Vision.

## 1. Inductive Biases

### Convolutional Neural Networks (CNNs)
CNNs are designed with strong inductive biases:
- **Locality**: Pixels are most correlated with their neighbors. Kernels (e.g., 3x3) only look at local regions.
- **Translation Invariance**: A feature (e.g., a cat ear) should be detected regardless of where it appears in the image. Weight sharing across positions enforces this.
- **Hierarchical Structure**: Early layers detect edges, middle layers detect shapes, and deep layers detect objects.

### Vision Transformers (ViT)
ViTs have much weaker inductive biases:
- **Global Context**: Self-attention allows every patch to attend to every other patch solely based on content interaction, regardless of distance.
- **Permutation Invariance (initially)**: Without Position Embeddings, the model treats the image as a bag of patches. Positional information must be learned or injected.
- **Data Hunger**: Because they lack the hard-coded assumptions of CNNs, ViTs typically require more data (or strong regularization) to learn these spatial relationships from scratch.

## 2. Architectural Differences

| Feature | CNN (ResNet) | Vision Transformer (ViT) |
| :--- | :--- | :--- |
| **Basic Unit** | Convolution + ReLU + Pooling | Self-Attention + MLP + LayerNorm |
| **Input processing** | Sliding Window (Kernel) | Patching + Linear Projection |
| **Receptive Field** | Grows gradually with depth | Global from the very first layer |
| **Downsampling** | Spatial dimensions decrease (H/2, H/4...) | Spatial dimensions typically constant (N patches) |
| **Computational Cost** | $O(H \times W)$ | $O(N^2)$ (quadratic with number of patches) |

## 3. Empirical Behavior

### Training Stability
CNNs are generally easier to optimize and converge faster on small datasets. ViTs are sensitive to optimizer choice (AdamW is standard) and learning rate schedules (warmup is crucial).

### Robustness
ViTs have shown greater robustness to texture bias and occlusions compared to CNNs, often focusing more on shape and global structure.

## 4. Conclusion
While CNNs remain efficient and effective for many standard tasks, ViTs offer superior scaling and global context modeling, especially when pre-trained on massive datasets (JFT-300M, ImageNet-21k).
