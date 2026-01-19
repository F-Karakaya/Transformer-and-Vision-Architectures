import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def get_cifar_loader(dataset_name='cifar10', root='./data', batch_size=128, num_workers=4, download=True, resize_size=None):
    """
    Creates DataLoaders for CIFAR-10 or CIFAR-100 datasets.
    
    Args:
        dataset_name (str): 'cifar10' or 'cifar100'.
        root (str): Directory to store data.
        batch_size (int): Batch size for training and evaluation.
        num_workers (int): Number of worker threads for loading data.
        download (bool): Whether to download the dataset.
        resize_size (int, optional): If provided, resizes images to (resize_size, resize_size).
                                     Useful for using models pre-trained on ImageNet (224x224).
    
    Returns:
        train_loader (DataLoader): Training data loader.
        test_loader (DataLoader): Test data loader.
        num_classes (int): Number of classes in the dataset.
        img_size (int): Image size (usually 32 for CIFAR).
    """
    
    if dataset_name.lower() == 'cifar10':
        stats = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        num_classes = 10
        DatasetClass = torchvision.datasets.CIFAR10
    elif dataset_name.lower() == 'cifar100':
        stats = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        num_classes = 100
        DatasetClass = torchvision.datasets.CIFAR100
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Define transforms
    train_transform_list = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ]
    
    test_transform_list = [
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ]

    # Resize if requested (e.g. for ViT which often expects larger inputs)
    if resize_size:
        train_transform_list.insert(0, transforms.Resize((resize_size, resize_size)))
        test_transform_list.insert(0, transforms.Resize((resize_size, resize_size)))
        img_size = resize_size
    else:
        img_size = 32

    train_transform = transforms.Compose(train_transform_list)
    test_transform = transforms.Compose(test_transform_list)

    trainset = DatasetClass(root=root, train=True, download=download, transform=train_transform)
    testset = DatasetClass(root=root, train=False, download=download, transform=test_transform)

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader, num_classes, img_size
