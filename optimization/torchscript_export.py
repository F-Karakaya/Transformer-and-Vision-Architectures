import torch
from models.cnn_resnet import get_resnet_model
from models.vit import VisionTransformer
import os
import argparse

def export_torchscript(model_type, img_size=32, output_dir="outputs/models"):
    print(f"Exporting {model_type} to TorchScript...")
    
    if model_type == 'cnn':
        model = get_resnet_model('resnet18', num_classes=10, input_img_size=img_size)
    else:
        # Using tiny ViT config for demo
        model = VisionTransformer(img_size=img_size, patch_size=4, embed_dim=192, depth=9, num_heads=3, num_classes=10)
    
    model.eval()
    dummy_input = torch.randn(1, 3, img_size, img_size)
    
    # Use trace (often safer for complex dynamic models than script unless written specifically for it)
    # However, for ViT with loops, script is better IF written well.
    # But timm's ViT is usually traceable. Ours is simple.
    
    try:
        traced_script_module = torch.jit.trace(model, dummy_input)
        save_path = os.path.join(output_dir, f"{model_type}_traced.pt")
        traced_script_module.save(save_path)
        print(f"Saved Traced TorchScript model to {save_path}")
    except Exception as e:
        print(f"Tracing failed: {e}")
        
    # Attempt scripting
    try:
        script_module = torch.jit.script(model)
        save_path = os.path.join(output_dir, f"{model_type}_scripted.pt")
        script_module.save(save_path)
        print(f"Saved Scripted TorchScript model to {save_path}")
    except Exception as e:
        print(f"Scripting failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', required=True, choices=['cnn', 'vit'])
    args = parser.parse_args()
    export_torchscript(args.model_type)
