# Inference Optimization

Deploying deep learning models requires balancing accuracy, latency, throughput, and memory usage. This repository explores three key optimization techniques.

## 1. TorchScript (JIT)

**What is it?**
TorchScript is a way to create serializable and optimizable models from PyTorch code. A TorchScript program can be saved from a Python process and loaded in a process where there is no Python dependency (e.g., C++ server).

**Methods:**
- **Tracing (`torch.jit.trace`)**: Records operations on a dummy input. Fast, but cannot handle control flow (if/else) dependent on data.
- **Scripting (`torch.jit.script`)**: Analyzes Python source code to compile it. Handles control flow but requires code to be written with type hints and specific constraints.

## 2. ONNX (Open Neural Network Exchange)

**What is it?**
ONNX is an open format built to represent machine learning models. It allows interoperability between frameworks (PyTorch -> ONNX -> TensorRT/OpenVINO).

**Benefits:**
- **Hardware Acceleration**: Run models on specialized hardware using optimized runtimes (e.g., NVIDIA TensorRT, Intel OpenVINO).
- **Platform Independence**: Deploy on edge devices, mobile, or cloud independent of the training framework.

## 3. Mixed Precision (FP16 / AMP)

**What is it?**
Standard training uses 32-bit floating point (FP32). Mixed precision uses 16-bit floating point (FP16) for arithmetic operations while keeping master weights in FP32.

**Inference Benefits:**
- **Speed**: Tensor Cores (NVIDIA Volta/Turing/Ampere) execute FP16 math much faster.
- **Memory**: FP16 tensors occupy half the memory, allowing larger batch sizes or smaller caching overhead.

**Usage in PyTorch:**
Use `torch.cuda.amp.autocast()` context manager:

```python
with torch.cuda.amp.autocast():
    output = model(input)
```

## Summary of Experiments

In this repository, we inspect the trade-offs:
- **Latency**: Time per single image.
- **Throughput**: Images processed per second (high batch size).
- **Memory**: VRAM usage.

Generally, ViTs have higher latency than ResNets for similar parameter counts due to the quadratic complexity of attention, but recent optimizations (FlashAttention) are narrowing this gap.
