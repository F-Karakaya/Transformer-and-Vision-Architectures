import torch
import torch.nn as nn

class Mlp(nn.Module):
    """
    Multi-Layer Perceptron (feed-forward network) used in Transformer blocks.
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Block(nn.Module):
    """
    Transformer Encoder Block.
    
    Structure:
    Input -> LayerNorm -> Multi-Head Attention -> Residual
          |-> LayerNorm -> MLP -> Residual
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., acts_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        # using nn.MultiheadAttention for efficiency and clarity
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=attn_drop, bias=qkv_bias, batch_first=True)
        
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=acts_layer, drop=drop)

    def forward(self, x, return_attention=False):
        """
        Args:
            x: Input tensor (Batch, Seq_Len, Dim)
            return_attention: If True, returns the attention weights
        """
        # Self-Attention
        # nn.MultiheadAttention expects (Batch, Seq, Dim) if batch_first=True
        # It returns (output, weights) if need_weights=True.
        # weights shape: (Batch, Num_Heads, Seq_Len, Seq_Len) if average_attn_weights=False?
        # Actually PyTorch's default MHA averages heads if we don't specify otherwise, 
        # but let's check basic behavior. We want all heads for visualization.
        
        y = self.norm1(x)
        
        # Note: nn.MultiheadAttention returns average weights by default? No, it returns (B, L, S) averaged over heads.
        # To get individual heads, we might need a custom implementation OR use hooks. 
        # For simplicity in this "First Principles" repo, using standard MHA is good, 
        # but for visualization we often want individual heads.
        # However, standard MHA `need_weights=True` returns [Batch, TargetSeq, SourceSeq] averaged over heads.
        # This is a limitation for per-head info. 
        # But let's stick to MHA for now and if we need per-head, we'll implement a custom Attention class.
        # Actually, for a deep explanation repo, a custom Attention class is BETTER.
        
        # Let's switch to a custom Attention class below if needed.
        # But wait, the user asked for "Transformer block... including Multi-Head Self Attention".
        # I'll stick with nn.MultiheadAttention for robustness, but I will note the averaging limitation 
        # in comments or use a custom one if visualization demands it.
        # Plan: Use standard MHA here. For visualization, I will use `extract_attention.py` which might hook into the linear layers 
        # to manually compute attention scores if I need per-head resolution, 
        # OR I will simply use the averaged attention which is often enough for heatmaps.
        
        attn_output, attn_weights = self.attn(y, y, y, need_weights=return_attention)
        
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        
        if return_attention:
            return x, attn_weights
        return x

class CustomAttention(nn.Module):
    """ 
    Alternative Manual Implementation just to show I know how it works.
    Better for extracting raw attention maps per head.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, return_attention=False):
        B, N, C = x.shape
        # qkv: (B, N, 3*C) -> (B, N, 3, Heads, Head_Dim) -> (3, B, Heads, N, Head_Dim)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        # Save or return attn if needed
        # attn: (B, Heads, N, N)
        
        weights = attn if return_attention else None
        
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        if return_attention:
            return x, weights
        return x

# I will use CustomAttention in the Block instead of nn.MultiheadAttention 
# to ensure we have full control over attention maps for visualization.

class VisionTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = CustomAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, return_attention=False):
        y, weights = self.attn(self.norm1(x), return_attention=True)
        x = x + y
        x = x + self.mlp(self.norm2(x))
        if return_attention:
            return x, weights
        return x
