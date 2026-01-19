import torch
import time
import argparse
import numpy as np
from models.cnn_resnet import get_resnet_model
from models.vit import VisionTransformer

def measure_inference(model, input_tensor, device, num_warmup=10, num_runs=50):
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_tensor)
            
    torch.cuda.synchronize() if device.type == 'cuda' else None
    
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.time()
            _ = model(input_tensor)
            torch.cuda.synchronize() if device.type == 'cuda' else None
            end = time.time()
            times.append(end - start)
            
    avg_time = np.mean(times)
    throughput = input_tensor.size(0) / avg_time
    
    return avg_time * 1000, throughput # ms, img/s

def benchmark(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking on {device}")
    
    # Create Dummy Input
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size).to(device)
    
    # Load Model
    if args.model_type == 'cnn':
        # Using ResNet18 as generic representative
        model = get_resnet_model('resnet18', num_classes=10, input_img_size=args.img_size).to(device)
    elif args.model_type == 'vit':
        if args.img_size == 32:
             model = VisionTransformer(img_size=32, patch_size=4, embed_dim=192, depth=9, num_heads=3, num_classes=10).to(device)
        else:
             model = VisionTransformer(img_size=args.img_size, patch_size=16, embed_dim=768, depth=12, num_heads=12, num_classes=10).to(device)
    else:
        raise ValueError("Unknown model type")

    # Memory (Reset before measurement)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    latency, throughput = measure_inference(model, x, device)
    
    mem_usage = 0
    if device.type == 'cuda':
        mem_usage = torch.cuda.max_memory_allocated() / (1024 * 1024) # MB

    print(f"Results for {args.model_type} (Batch {args.batch_size}):")
    print(f"  Latency: {latency:.2f} ms")
    print(f"  Throughput: {throughput:.2f} img/s")
    print(f"  Peak Memory: {mem_usage:.2f} MB")
    
    return latency, throughput, mem_usage

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--img_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    benchmark(args)
