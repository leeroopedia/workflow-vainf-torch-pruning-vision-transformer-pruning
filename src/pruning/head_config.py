"""Attention head registration for different transformer architectures.

Before pruning, the pruner needs to know how many attention heads each Q/K/V
projection layer has.  This module builds the ``num_heads`` dictionary and
the ``ignored_layers`` list for timm, HuggingFace ViT, and HuggingFace BERT.
"""

import logging
from typing import Dict, List, Tuple

import torch.nn as nn

logger = logging.getLogger(__name__)


def register_timm_heads(
    model: nn.Module,
    bottleneck: bool = False,
) -> Tuple[Dict[nn.Module, int], List[nn.Module]]:
    """Register attention head configuration for a timm ViT model.

    For timm ViTs, each Attention module has a fused ``qkv`` projection
    that outputs 3 * num_heads * head_dim channels.  We map ``m.qkv`` to
    ``m.num_heads``.

    Args:
        model: A timm ViT model.
        bottleneck: If True, also ignore FFN output layers (fc2) so only
            internal dimensions are pruned.

    Returns:
        Tuple of (num_heads dict, ignored_layers list).
    """
    import timm.models.vision_transformer as vit_module

    num_heads: Dict[nn.Module, int] = {}
    ignored_layers: List[nn.Module] = [model.head]

    for m in model.modules():
        if isinstance(m, vit_module.Attention):
            num_heads[m.qkv] = m.num_heads
        if bottleneck and isinstance(m, vit_module.Mlp):
            ignored_layers.append(m.fc2)

    logger.info(
        "Registered %d attention layers, %d ignored layers (timm)",
        len(num_heads),
        len(ignored_layers),
    )
    return num_heads, ignored_layers


def register_hf_vit_heads(
    model: nn.Module,
    bottleneck: bool = False,
) -> Tuple[Dict[nn.Module, int], List[nn.Module]]:
    """Register attention head configuration for a HuggingFace ViT model.

    HuggingFace ViT uses separate query/key/value projections inside
    ``ViTSelfAttention``.  Each is mapped to the same head count.

    Args:
        model: A HuggingFace ViTForImageClassification model.
        bottleneck: If True, also ignore ViTSelfOutput dense layers.

    Returns:
        Tuple of (num_heads dict, ignored_layers list).
    """
    from transformers.models.vit.modeling_vit import ViTSelfAttention, ViTSelfOutput

    num_heads: Dict[nn.Module, int] = {}
    ignored_layers: List[nn.Module] = [model.classifier]

    for m in model.modules():
        if isinstance(m, ViTSelfAttention):
            num_heads[m.query] = m.num_attention_heads
            num_heads[m.key] = m.num_attention_heads
            num_heads[m.value] = m.num_attention_heads
        if bottleneck and isinstance(m, ViTSelfOutput):
            ignored_layers.append(m.dense)

    logger.info(
        "Registered %d projection layers, %d ignored layers (HF ViT)",
        len(num_heads),
        len(ignored_layers),
    )
    return num_heads, ignored_layers


def register_hf_bert_heads(
    model: nn.Module,
) -> Tuple[Dict[nn.Module, int], List[nn.Module]]:
    """Register attention head configuration for a HuggingFace BERT model.

    BERT uses separate query/key/value projections inside ``BertSelfAttention``.

    Args:
        model: A HuggingFace BertModel.

    Returns:
        Tuple of (num_heads dict, ignored_layers list).
    """
    from transformers.models.bert.modeling_bert import BertSelfAttention

    num_heads: Dict[nn.Module, int] = {}
    ignored_layers: List[nn.Module] = [model.pooler]

    for m in model.modules():
        if isinstance(m, BertSelfAttention):
            num_heads[m.query] = m.num_attention_heads
            num_heads[m.key] = m.num_attention_heads
            num_heads[m.value] = m.num_attention_heads

    logger.info(
        "Registered %d projection layers, %d ignored layers (HF BERT)",
        len(num_heads),
        len(ignored_layers),
    )
    return num_heads, ignored_layers
