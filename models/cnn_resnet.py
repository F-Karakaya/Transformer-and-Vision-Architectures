import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50

def get_resnet_model(model_name='resnet18', num_classes=10, pretrained=False, input_img_size=32):
    """
    Returns a ResNet model, modifying the initial layers if the input image size is small (e.g. CIFAR).
    
    Args:
        model_name (str): 'resnet18', 'resnet34', or 'resnet50'.
        num_classes (int): Number of output classes.
        pretrained (bool): Whether to load ImageNet pre-trained weights.
        input_img_size (int): Size of input images. If < 64, initial conv/pooling is modified.
    """
    
    # Load base model
    if model_name == 'resnet18':
        model = resnet18(pretrained=pretrained)
    elif model_name == 'resnet34':
        model = resnet34(pretrained=pretrained)
    elif model_name == 'resnet50':
        model = resnet50(pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # Modify first layer for small images (CIFAR-10 is 32x32)
    # Standard ResNet: Conv7x7, stride 2, padding 3 -> output 16x16
    #                  MaxPool 3x3, stride 2 -> output 8x8
    # This is too aggressive for 32x32 inputs (feature map becomes 1x1 too fast).
    if input_img_size < 64:
        print(f"Adapting {model_name} for small input size: {input_img_size}x{input_img_size}")
        # Replace first conv layer: 7x7, stride 2 -> 3x3, stride 1
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # Remove maxpool layer (make it identity)
        model.maxpool = nn.Identity()

    # Modify final FC layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    return model

if __name__ == "__main__":
    # Sanity check
    net = get_resnet_model('resnet18', num_classes=10, input_img_size=32)
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(f"Output shape: {y.shape}") # Should be [2, 10]
