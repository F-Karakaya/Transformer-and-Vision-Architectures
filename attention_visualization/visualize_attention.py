import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def visualize_rollout(img_path, mask, grid_size, save_path):
    """
    Overlays attention mask on the original image.
    
    Args:
        img_path: Path to original image.
        mask: Attention mask vector (N-1).
        grid_size: (H_grid, W_grid) e.g. (8, 8).
        save_path: Output path.
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image {img_path}")
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    
    # Reshape mask to grid
    mask = mask.view(grid_size) # (8, 8)
    mask = mask.numpy()
    
    # Resize mask to image size
    mask_resized = cv2.resize(mask, (W, H))
    
    # Normalize mask
    mask_resized = (mask_resized - mask_resized.min()) / (mask_resized.max() - mask_resized.min())
    
    # Generate heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * mask_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    superimposed = np.uint8(0.5 * img + 0.5 * heatmap)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title("Original")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(mask_resized, cmap='jet')
    plt.title("Attention Map")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(superimposed)
    plt.title("Overlay")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved visualization to {save_path}")
