"""Attention forward-pass patch for timm Vision Transformers.

After pruning, the original timm Attention.forward() hardcodes the channel
dimension C when reshaping the output (``x.reshape(B, N, C)``).  Because
pruning changes channel counts, we replace it with a dynamic reshape
(``x.reshape(B, N, -1)``) so the forward pass works with any pruned width.
"""

import torch
import torch.nn.functional as F


def patched_timm_attention_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for ``timm.models.vision_transformer.Attention.forward``.

    The only change vs. the upstream implementation is the output reshape:
    ``x.reshape(B, N, -1)`` instead of ``x.reshape(B, N, C)``.

    Reference:
        https://github.com/huggingface/pytorch-image-models/blob/054c763/timm/models/vision_transformer.py#L79
    """
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)

    if self.fused_attn:
        x = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
    else:
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

    # Dynamic reshape — the key difference from the original
    x = x.transpose(1, 2).reshape(B, N, -1)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x
