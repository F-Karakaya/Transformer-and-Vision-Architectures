import torch
import torch.nn as nn
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import argparse
from tqdm import tqdm

from models.cnn_resnet import get_resnet_model
from models.vit import VisionTransformer

def evaluate_model(model, dataloader, device):
    model.eval()
    correct_1 = 0
    correct_5 = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            # Top-1
            _, pred_1 = outputs.max(1)
            correct_1 += pred_1.eq(labels).sum().item()
            
            # Top-5
            _, pred_5 = outputs.topk(5, 1, largest=True, sorted=True)
            labels_expand = labels.view(labels.size(0), 1).expand_as(pred_5)
            correct_5 += pred_5.eq(labels_expand).sum().item()
            
            total += labels.size(0)
            
    return 100. * correct_1 / total, 100. * correct_5 / total

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True, choices=['cnn', 'vit'])
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='cifar10')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--img_size', type=int, default=32)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Data (Minimal loader for eval)
    stats = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])
    dataset = CIFAR10(root='./data', train=False, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Load Model
    if args.model_type == 'cnn':
        # Assuming ResNet18 for now, ideally config should control this
        model = get_resnet_model('resnet18', num_classes=10, input_img_size=args.img_size)
    else:
        # Assuming 'tiny' params for now or standard base
        # Ideally load params from a saved config or args
        if args.img_size == 32:
            model = VisionTransformer(img_size=32, patch_size=4, embed_dim=192, depth=9, num_heads=3, num_classes=10)
        else:
            model = VisionTransformer(img_size=args.img_size, patch_size=16, embed_dim=768, depth=12, num_heads=12, num_classes=10)
            
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    
    top1, top5 = evaluate_model(model, loader, device)
    print(f"Model: {args.model_type}")
    print(f"Top-1 Accuracy: {top1:.2f}%")
    print(f"Top-5 Accuracy: {top5:.2f}%")
