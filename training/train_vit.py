import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import argparse
import os
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from datasets.cifar_loader import get_cifar_loader
from models.vit import VisionTransformer

def train(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data - ViT might need resizing if not designed for 32x32
    # Our simple ViT implementation supports 32x32 via params, but standard ViT uses 224
    vit_cfg = cfg['models']['vit']
    img_size = vit_cfg.get('img_size', 224)
    
    train_loader, test_loader, num_classes, _ = get_cifar_loader(
        dataset_name=cfg['dataset']['name'],
        root=cfg['dataset']['root'],
        batch_size=cfg['dataset']['batch_size'],
        num_workers=cfg['dataset']['num_workers'],
        resize_size=img_size
    )

    # Model
    model = VisionTransformer(
        img_size=img_size,
        patch_size=vit_cfg['patch_size'],
        in_chans=3,
        num_classes=num_classes,
        embed_dim=vit_cfg['embed_dim'],
        depth=vit_cfg['depth'],
        num_heads=vit_cfg['num_heads'],
        mlp_ratio=vit_cfg['mlp_ratio'],
        drop_rate=vit_cfg['drop_rate']
    ).to(device)

    # Optimization
    criterion = nn.CrossEntropyLoss()
    # ViT usually needs AdamW
    optimizer = optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'], weight_decay=cfg['training']['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['training']['epochs'])

    # Logging
    log_dir = os.path.join("outputs", "logs", f"vit_{int(time.time())}")
    writer = SummaryWriter(log_dir)
    model_save_dir = os.path.join("outputs", "models")
    os.makedirs(model_save_dir, exist_ok=True)

    best_acc = 0.0

    print(f"Starting generic training for ViT on {cfg['dataset']['name']}...")

    for epoch in range(cfg['training']['epochs']):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['training']['epochs']}")
        for i, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': running_loss/(i+1), 'acc': 100.*correct/total})

        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total
        print(f"Validation Accuracy: {val_acc:.2f}%")

        writer.add_scalar('Loss/train', running_loss/len(train_loader), epoch)
        writer.add_scalar('Accuracy/train', 100.*correct/total, epoch)
        writer.add_scalar('Loss/test', val_loss/len(test_loader), epoch)
        writer.add_scalar('Accuracy/test', val_acc, epoch)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(model_save_dir, "best_vit.pth"))

    print("Finished Training")
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='training/config.yaml', help='Path to config file')
    args = parser.parse_args()
    train(args.config)
