# Transformer and Vision Architectures

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## 📌 Project Overview

This repository provides a comprehensive, research-grade implementation and comparison of **Convolutional Neural Networks (CNNs)** and **Vision Transformers (ViTs)**. It is designed to demonstrate deep understanding of architectural differences, self-attention mechanisms, and inference optimization techniques from first principles.

The core objective is to analyze how local inductive biases (CNNs) compare to global attention mechanisms (ViTs) in terms of:
- **Accuracy**: Training dynamics on CIFAR-10.
- **Interpretability**: Visualizing what the model "sees" via self-attention rollout.
- **Efficiency**: Benchmarking latency, throughput, and memory usage.

## 🏗️ Repository Structure

![Architecture Diagram](outputs/diagrams/architecture_flow.png)

```
├── datasets/                 # Data loading logic (CIFAR-10, ImageNet Subset)
├── models/                   # Architecture definitions (ResNet, manual ViT)
├── training/                 # Training loops and configuration
├── evaluation/               # Accuracy metrics and inference benchmarks
├── attention_visualization/  # Extraction and plotting of attention maps
├── optimization/             # TorchScript, ONNX, and FP16 export scripts
├── outputs/                  # Artifacts: Models, Logs, Figures, Diagrams
├── docs/                     # Technical documentation
└── training/config.yaml      # Centralized configuration
```

## 🚀 Installation

Clone the repository:
```bash
git clone https://github.com/F-Karakaya/Transformer-and-Vision-Architectures.git
cd Transformer-and-Vision-Architectures
```

Install dependencies:
```bash
pip install torch torchvision timm einops matplotlib seaborn tqdm opencv-python tensorboard pyyaml
```

## ⚡ Execution Guide

### 1. Training
Train both the CNN baseline and Vision Transformer:
```bash
python -m training.train_cnn
python -m training.train_vit
```
Configuration (epochs, batch size) can be modified in `training/config.yaml`.

### 2. Evaluation & Benchmarking
Compare model performance (Latency, Throughput, Memory):
```bash
python -m evaluation.compare_models
```

### 3. Attention Visualization
Generate heatmaps showing where the ViT focuses:
```bash
python -m attention_visualization.run_viz
```
Results will be saved to `outputs/figures/attention_map.png`.

### 4. Optimization
Export models for deployment:
```bash
python -m optimization.torchscript_export --model_type vit
python -m optimization.onnx_export --model_type vit
```

## 🔍 CNN vs Transformer: Key Insights

We implement a **ResNet** (representing CNNs) and a **Vision Transformer** (ViT) from scratch.

- **CNNs** rely on **Convolution**, which is local and translation invariant. This makes them data-efficient but potentially limited in capturing long-range dependencies.
- **ViTs** rely on **Self-Attention**, which is global (every patch attends to every other patch). This allows for better global context modeling but requires more data or regularization.

See [docs/cnn_vs_transformer.md](docs/cnn_vs_transformer.md) for a theoretical deep dive.

## 🧠 Attention Mechanism

The repository implements a custom Transformer Block to extract internal attention weights. We use **Attention Rollout** to visualize how information flows from the input image to the final classification token.

See [docs/attention_mechanism.md](docs/attention_mechanism.md) for the mathematical formulation.

## 🛠️ Inference Optimization

We explore three techniques to accelerate inference:
1.  **TorchScript (Trace/Script)**: For JIT compilation.
2.  **ONNX**: For interoperability and runtime acceleration.
3.  **Mixed Precision (FP16)**: For faster math on Tensor Cores.

See [docs/inference_optimization.md](docs/inference_optimization.md) for details.

## 📊 Results

> [!NOTE]
> These runs were performed for testing purposes with **two epochs** each. For convergence on CIFAR-10, we recommend training for at least 50-100 epochs.

### Performance Comparison
*The following plots are generated from `evaluation/compare_models.py`.*

| Metric | CNN (ResNet18) | Vision Transformer (Tiny) |
| :--- | :--- | :--- |
| **Inductive Bias** | Strong (Local) | Weak (Global) |
| **Inference Speed** | Generally Faster (Linear Scaling) | Slower (Quadratic w.r.t tokens) |

#### Quantitative Benchmarks (Batch Size 32, GPU)
| Model | Latency (ms) | Throughput (img/s) | Peak Memory (MB) | FP16 Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **CNN (ResNet)** | 5.16 ms | 6202.83 | 91.32 MB | 1.77x |
| **ViT (Tiny)** | 5.51 ms | 5811.86 | 43.88 MB | 1.24x |

![Latency Comparison](outputs/figures/latency_comparison.png)

### Attention Visualization
We visualize the **Self-Attention Maps** to understand the model's focus. Unlike CNN saliency maps effectively showing gradients, these maps show direct weight connectivity.

![Attention Map](outputs/figures/attention_map.png)

---

## 👤 Author

**Furkan Karakaya**
AI & Computer Vision Engineer

📧 [se.furkankarakaya@gmail.com](mailto:se.furkankarakaya@gmail.com)

---

⭐ If this project helps your workflow or research, consider starring the repository.

---
