"""Pruner creation, execution, and post-pruning attribute updates.

This module handles:
1. Creating a BasePruner with the correct head pruning strategy.
2. Running the pruner in interactive mode.
3. Updating attention module attributes (num_heads, head_dim, etc.)
   to match the new pruned dimensions.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def create_pruner(
    model: nn.Module,
    example_inputs,
    importance,
    num_heads: Dict[nn.Module, int],
    ignored_layers: List[nn.Module],
    pruning_ratio: float = 0.5,
    prune_num_heads: bool = False,
    prune_head_dims: bool = True,
    head_pruning_ratio: float = 0.5,
    global_pruning: bool = False,
    round_to: int = 1,
    output_transform: Optional[Callable] = None,
):
    """Create a Torch-Pruning BasePruner configured for transformers.

    Args:
        model: Target model.
        example_inputs: Dummy inputs for dependency graph tracing.
        importance: Importance estimator instance.
        num_heads: Mapping from Q/K/V layers to their head count.
        ignored_layers: Layers to skip during pruning (e.g., classifier head).
        pruning_ratio: Target ratio of channels/dimensions to remove.
        prune_num_heads: If True, remove entire attention heads.
        prune_head_dims: If True, reduce the dimension of each head.
        head_pruning_ratio: Fraction of heads to remove (only when prune_num_heads=True).
        global_pruning: If True, rank all channels globally; if False, use uniform per-layer ratio.
        round_to: Round remaining channels to multiples of this value.
        output_transform: Optional function to transform model output for tracing.

    Returns:
        Configured BasePruner instance.
    """
    import torch_pruning as tp

    logger.info(
        "Creating pruner: ratio=%.2f, global=%s, prune_heads=%s, prune_dims=%s",
        pruning_ratio,
        global_pruning,
        prune_num_heads,
        prune_head_dims,
    )

    pruner = tp.pruner.BasePruner(
        model,
        example_inputs,
        global_pruning=global_pruning,
        importance=importance,
        pruning_ratio=pruning_ratio,
        ignored_layers=ignored_layers,
        num_heads=num_heads,
        prune_num_heads=prune_num_heads,
        prune_head_dims=prune_head_dims,
        head_pruning_ratio=head_pruning_ratio,
        round_to=round_to,
        output_transform=output_transform,
    )

    logger.info("Pruner created with %d groups in dependency graph.", len(list(pruner.DG.get_all_groups())))
    return pruner


def execute_pruning(pruner) -> int:
    """Run the pruner in interactive mode, pruning all groups.

    Args:
        pruner: A configured BasePruner.

    Returns:
        Number of groups pruned.
    """
    count = 0
    for group in pruner.step(interactive=True):
        group.prune()
        count += 1

    logger.info("Pruned %d groups.", count)
    return count


def update_attention_attributes(
    model: nn.Module,
    pruner,
    model_type: str = "timm",
) -> None:
    """Update attention module attributes after pruning.

    Transformer implementations store num_heads, head_dim, and all_head_size
    as attributes used during the forward pass for tensor reshaping.  After
    pruning changes the actual weight dimensions, these attributes must be
    updated to match.

    Args:
        model: The pruned model.
        pruner: The pruner that was used (provides updated num_heads).
        model_type: One of 'timm', 'hf_vit', or 'hf_bert'.
    """
    if model_type == "timm":
        _update_timm_attention(model, pruner)
    elif model_type == "hf_vit":
        _update_hf_vit_attention(model, pruner)
    elif model_type == "hf_bert":
        _update_hf_bert_attention(model, pruner)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _update_timm_attention(model: nn.Module, pruner) -> None:
    """Update timm Attention attributes after pruning."""
    import timm.models.vision_transformer as vit_module

    for idx, m in enumerate(model.modules()):
        if isinstance(m, vit_module.Attention):
            old_heads = m.num_heads
            old_dim = m.head_dim
            m.num_heads = pruner.num_heads[m.qkv]
            m.head_dim = m.qkv.out_features // (3 * m.num_heads)
            logger.info(
                "Attention #%d: num_heads %d -> %d, head_dim %d -> %d",
                idx, old_heads, m.num_heads, old_dim, m.head_dim,
            )


def _update_hf_vit_attention(model: nn.Module, pruner) -> None:
    """Update HuggingFace ViTSelfAttention attributes after pruning."""
    from transformers.models.vit.modeling_vit import ViTSelfAttention

    for m in model.modules():
        if isinstance(m, ViTSelfAttention):
            old_heads = m.num_attention_heads
            old_dim = m.attention_head_size
            m.num_attention_heads = pruner.num_heads[m.query]
            m.attention_head_size = m.query.out_features // m.num_attention_heads
            m.all_head_size = m.query.out_features
            logger.info(
                "ViTSelfAttention: heads %d -> %d, head_dim %d -> %d, all_head_size %d",
                old_heads, m.num_attention_heads, old_dim, m.attention_head_size, m.all_head_size,
            )


def _update_hf_bert_attention(model: nn.Module, pruner) -> None:
    """Update HuggingFace BertSelfAttention attributes after pruning."""
    from transformers.models.bert.modeling_bert import BertSelfAttention

    for m in model.modules():
        if isinstance(m, BertSelfAttention):
            old_heads = m.num_attention_heads
            old_dim = m.attention_head_size
            m.num_attention_heads = pruner.num_heads[m.query]
            m.attention_head_size = m.query.out_features // m.num_attention_heads
            m.all_head_size = m.query.out_features
            logger.info(
                "BertSelfAttention: heads %d -> %d, head_dim %d -> %d, all_head_size %d",
                old_heads, m.num_attention_heads, old_dim, m.attention_head_size, m.all_head_size,
            )
