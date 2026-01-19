import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import os

def get_imagenet_subset_loader(root, batch_size=128, num_workers=4, resize_size=224):
    """
    Creates DataLoaders for an ImageNet-style directory structure:
    root/
      train/
         class1/
         class2/
      val/
         class1/
         class2/

    Args:
        root (str): Path to the dataset root.
        batch_size (int): Batch size.
        num_workers (int): Number of worker threads.
        resize_size (int): Input image size (default 224).

    Returns:
        train_loader (DataLoader)
        val_loader (DataLoader)
        num_classes (int)
    """
    
    # Standard ImageNet normalization
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(resize_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(resize_size),
        transforms.ToTensor(),
        normalize,
    ])

    train_dir = os.path.join(root, 'train')
    val_dir = os.path.join(root, 'val')

    if not os.path.exists(train_dir):
        # Fallback if structure is just root/class1, etc.
        # But proper usage expects train/val split.
        raise FileNotFoundError(f"Training directory not found at {train_dir}")
    
    train_dataset = ImageFolder(train_dir, transform=train_transform)
    val_dataset = ImageFolder(val_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, len(train_dataset.classes)
