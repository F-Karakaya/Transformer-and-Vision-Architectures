import torch
import time
import argparse
from models.cnn_resnet import get_resnet_model
from models.vit import VisionTransformer

def benchmark_fp16(model_type, img_size=32, batch_size=64):
    if not torch.cuda.is_available():
        print("CUDA not available, skipping FP16 benchmark.")
        return

    device = torch.device('cuda')
    print(f"Benchmarking FP16 Inference for {model_type}...")
    
    if model_type == 'cnn':
        model = get_resnet_model('resnet18', num_classes=10, input_img_size=img_size).to(device)
    else:
        model = VisionTransformer(img_size=img_size, patch_size=4, embed_dim=192, depth=9, num_heads=3, num_classes=10).to(device)
    
    model.eval()
    input_tensor = torch.randn(batch_size, 3, img_size, img_size).to(device)

    # Warmup
    for _ in range(10):
        with torch.cuda.amp.autocast():
            _ = model(input_tensor)
            
    torch.cuda.synchronize()
    
    # FP32
    start = time.time()
    for _ in range(50):
        _ = model(input_tensor)
    torch.cuda.synchronize()
    fp32_time = (time.time() - start) / 50
    
    # FP16
    start = time.time()
    for _ in range(50):
        with torch.cuda.amp.autocast():
            _ = model(input_tensor)
    torch.cuda.synchronize()
    fp16_time = (time.time() - start) / 50
    
    print(f"FP32 Latency: {fp32_time*1000:.2f} ms")
    print(f"FP16 Latency: {fp16_time*1000:.2f} ms")
    print(f"Speedup: {fp32_time/fp16_time:.2f}x")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', required=True, choices=['cnn', 'vit'])
    args = parser.parse_args()
    benchmark_fp16(args.model_type)
