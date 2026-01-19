import subprocess
import matplotlib.pyplot as plt
import os
import re

def parse_output(output):
    latency = float(re.search(r"Latency: ([\d\.]+) ms", output).group(1))
    throughput = float(re.search(r"Throughput: ([\d\.]+) img/s", output).group(1))
    memory = float(re.search(r"Peak Memory: ([\d\.]+) MB", output).group(1))
    return latency, throughput, memory

def run_comparison():
    batch_sizes = [1, 16, 32, 64, 128]
    cnn_latencies = []
    vit_latencies = []
    
    print("Running Comparison Benchmark...")
    
    for b in batch_sizes:
        print(f"Benchmarking Batch Size {b}...")
        
        # Run CNN
        cmd_cnn = f"python -m evaluation.inference_benchmark --model_type cnn --batch_size {b} --img_size 32"
        res_cnn = subprocess.check_output(cmd_cnn, shell=True).decode("utf-8")
        l_cnn, _, _ = parse_output(res_cnn)
        cnn_latencies.append(l_cnn)
        
        # Run ViT
        cmd_vit = f"python -m evaluation.inference_benchmark --model_type vit --batch_size {b} --img_size 32"
        res_vit = subprocess.check_output(cmd_vit, shell=True).decode("utf-8")
        l_vit, _, _ = parse_output(res_vit)
        vit_latencies.append(l_vit)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(batch_sizes, cnn_latencies, marker='o', label='ResNet (CNN)')
    plt.plot(batch_sizes, vit_latencies, marker='s', label='ViT')
    plt.xlabel('Batch Size')
    plt.ylabel('Latency (ms)')
    plt.title('Inference Latency: CNN vs ViT (CIFAR-10 Scale)')
    plt.grid(True)
    plt.legend()
    
    out_path = os.path.join("outputs", "figures", "latency_comparison.png")
    plt.savefig(out_path)
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    run_comparison()
