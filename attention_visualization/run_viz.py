import torch
import torchvision
import cv2
import os
import matplotlib.pyplot as plt
from models.vit import VisionTransformer
from attention_visualization.extract_attention import get_attention_maps, attention_rollout
from attention_visualization.visualize_attention import visualize_rollout

def run_viz():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Model (Tiny ViT)
    model = VisionTransformer(img_size=32, patch_size=4, embed_dim=192, depth=9, num_heads=3, num_classes=10).to(device)
    # Load checkpoint if exists, else random (for demo random is fine if training didn't finish, but we try to load)
    ckpt_path = "outputs/models/best_vit.pth"
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        print("No checkpoint found, using random weights for demo.")

    # Get a sample image from CIFAR
    stats = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    # We need the original image for visualization, and tensor for model
    dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True)
    img_pil, _ = dataset[0] # Typical 'frog'
    
    # Save original for reference
    img_pil.save("outputs/figures/sample_input.png")
    
    # Preprocess
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(*stats)
    ])
    
    x = transform(img_pil).unsqueeze(0).to(device)
    
    # Extract
    attentions = get_attention_maps(model, x, device)
    
    # Rollout
    mask = attention_rollout(attentions)
    
    # Visualize
    # Grid size for 32x32 with patch 4 is 8x8
    visualize_rollout("outputs/figures/sample_input.png", mask, grid_size=(8, 8), save_path="outputs/figures/attention_map.png")

if __name__ == "__main__":
    run_viz()
