import torch
from models.cnn_resnet import get_resnet_model
from models.vit import VisionTransformer
import os
import argparse

def export_onnx(model_type, img_size=32, output_dir="outputs/models"):
    print(f"Exporting {model_type} to ONNX...")
    
    if model_type == 'cnn':
        model = get_resnet_model('resnet18', num_classes=10, input_img_size=img_size)
    else:
        model = VisionTransformer(img_size=img_size, patch_size=4, embed_dim=192, depth=9, num_heads=3, num_classes=10)
    
    model.eval()
    dummy_input = torch.randn(1, 3, img_size, img_size)
    
    save_path = os.path.join(output_dir, f"{model_type}.onnx")
    
    torch.onnx.export(model,               # model being run
                      dummy_input,         # model input (or a tuple for multiple inputs)
                      save_path,           # where to save the model (can be a file or file-like object)
                      export_params=True,  # store the trained parameter weights inside the model file
                      opset_version=11,    # the ONNX version to export the model to
                      do_constant_folding=True,  # whether to execute constant folding for optimization
                      input_names = ['input'],   # the model's input names
                      output_names = ['output'], # the model's output names
                      dynamic_axes={'input' : {0 : 'batch_size'},    # variable length axes
                                    'output' : {0 : 'batch_size'}})
    
    print(f"Saved ONNX model to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', required=True, choices=['cnn', 'vit'])
    args = parser.parse_args()
    export_onnx(args.model_type)
