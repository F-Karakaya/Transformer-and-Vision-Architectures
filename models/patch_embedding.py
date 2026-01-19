import torch
import torch.nn as nn

class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding.
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        # Use Conv2d to implement the patch projection
        # Kernel size = patch size, Stride = patch size -> effectively flattens each patch
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            embedding: Tensor of shape (B, N, D) where N=num_patches, D=embed_dim
        """
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        
        # (B, C, H, W) -> (B, D, H/P, W/P)
        x = self.proj(x)
        
        # Flatten: (B, D, H/P, W/P) -> (B, D, N)
        x = x.flatten(2)
        
        # Transpose: (B, D, N) -> (B, N, D)
        x = x.transpose(1, 2)
        
        return x
