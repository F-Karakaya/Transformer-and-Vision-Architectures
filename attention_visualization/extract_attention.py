import torch

def get_attention_maps(model, input_tensor, device):
    """
    Extracts attention weights from all Transformer blocks.
    
    Args:
        model: The VisionTransformer model.
        input_tensor: Input image (1, C, H, W).
        device: Torch device.
        
    Returns:
        attentions: List of attention tensors from each block.
    """
    model.eval()
    attentions = []

    # Hook function to capture attention weights
    def get_attn_hook(module, input, output):
        # output is (x, weights) because we forced return_attention=True in Block? 
        # Wait, the Block.forward returns x or (x, weights).
        # We can't easily force the block to return weights via a simple hook on the block 
        # because the block signature changes output.
        
        # Better approach: Hook onto the 'attn' submodule (CustomAttention) inside the block.
        # CustomAttention.forward returns x, or (x, weights).
        # But we need to make sure the model actually calls it with return_attention=True?
        # Or we can just capture the internal activation in the Attention module.
        # Our CustomAttention computes `attn` (B, Heads, N, N). We can grab that.
        pass

    # Actually, hooking local variables is hard.
    # Easiest way with our Custom Model:
    # Iterate through blocks manually.
    
    x = model.patch_embed(input_tensor)
    cls_tokens = model.cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)
    x = x + model.pos_embed
    x = model.pos_drop(x)
    
    for blk in model.blocks:
        x, attn = blk(x, return_attention=True)
        attentions.append(attn.cpu())
        
    # We ignore the rest of the forward pass (norm, head) since we just want attention.
    return attentions

def attention_rollout(attentions):
    """
    Computes Attention Rollout to visualize what the model looks at.
    Ref: Abnar & Zuidema, "Quantifying Attention Flow in Transformers"
    
    Args:
        attentions: List of (B, Heads, N, N) tensors.
        
    Returns:
        mask: (N, N) attention mask.
    """
    # Average over heads
    # result shape: (B, N, N)
    
    result = torch.eye(attentions[0].size(-1))
    
    with torch.no_grad():
        for attn in attentions:
            # attn: (B, Heads, N, N)
            attn_heads_mean = attn.mean(dim=1) # (B, N, N)
            
            # Add residual connection (identity matrix)
            # A_tilde = 0.5 * A + 0.5 * I
            # Or usually A + I normalized.
            # Rollout: Joint Attention = Matrix Mult of layers.
            
            # Simple Rollout:
            # A_hat = A + I
            # A_hat = A_hat / A_hat.sum(dim=-1)
            # joint = A_hat @ joint
            
            I = torch.eye(attn_heads_mean.size(-1))
            a_hat = 0.5 * attn_heads_mean[0] + 0.5 * I
            a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True)
            
            result = torch.matmul(a_hat, result)
            
    # Look at the row corresponding to CLS token (index 0) mapping to all other tokens
    mask = result[0, 1:] # Drop CLS-to-CLS
    
    # Reshape to grid
    return mask
