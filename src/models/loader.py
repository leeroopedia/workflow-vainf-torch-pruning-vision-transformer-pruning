"""Model loading functions for various transformer architectures.

Supports three model sources:
- timm (PyTorch Image Models): ViT, DeiT, Swin, etc.
- HuggingFace Transformers: ViTForImageClassification
- HuggingFace Transformers: BERT variants
"""

import logging
from typing import Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def load_timm_model(
    model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    device: str = "cpu",
) -> nn.Module:
    """Load a Vision Transformer from the timm library.

    Args:
        model_name: timm model identifier (e.g., 'vit_base_patch16_224', 'deit_base_patch16_224').
        pretrained: Whether to load pretrained ImageNet weights.
        device: Target device ('cpu' or 'cuda').

    Returns:
        Loaded model in eval mode on the target device.
    """
    import timm

    logger.info("Loading timm model: %s (pretrained=%s)", model_name, pretrained)
    model = timm.create_model(model_name, pretrained=pretrained)
    model = model.eval().to(device)
    logger.info("Model loaded with %d parameters", sum(p.numel() for p in model.parameters()))
    return model


def load_hf_vit_model(
    model_name: str = "google/vit-base-patch16-224",
    device: str = "cpu",
) -> nn.Module:
    """Load a ViT model from HuggingFace Transformers.

    Args:
        model_name: HuggingFace model identifier (e.g., 'google/vit-base-patch16-224').
        device: Target device ('cpu' or 'cuda').

    Returns:
        Loaded ViTForImageClassification model on the target device.
    """
    from transformers import ViTForImageClassification

    logger.info("Loading HuggingFace ViT: %s", model_name)
    model = ViTForImageClassification.from_pretrained(model_name)
    model = model.to(device)
    logger.info("Model loaded with %d parameters", sum(p.numel() for p in model.parameters()))
    return model


def load_hf_bert_model(
    model_name: str = "bert-base-uncased",
    device: str = "cpu",
) -> nn.Module:
    """Load a BERT model from HuggingFace Transformers.

    Args:
        model_name: HuggingFace model identifier (e.g., 'bert-base-uncased').
        device: Target device ('cpu' or 'cuda').

    Returns:
        Loaded BertModel on the target device.
    """
    from transformers import BertModel

    logger.info("Loading HuggingFace BERT: %s", model_name)
    model = BertModel.from_pretrained(model_name)
    model = model.to(device)
    logger.info("Model loaded with %d parameters", sum(p.numel() for p in model.parameters()))
    return model


def get_example_inputs(
    model_type: str,
    device: str = "cpu",
    batch_size: int = 1,
) -> torch.Tensor:
    """Create example inputs appropriate for the model type.

    Args:
        model_type: One of 'timm', 'hf_vit', or 'hf_bert'.
        device: Target device.
        batch_size: Batch size for the dummy input.

    Returns:
        Example input tensor(s) for dependency graph tracing.
    """
    if model_type in ("timm", "hf_vit"):
        return torch.randn(batch_size, 3, 224, 224).to(device)
    elif model_type == "hf_bert":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        inputs = tokenizer("Example input for tracing", return_tensors="pt")
        return {k: v.to(device) for k, v in inputs.items()}
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Expected 'timm', 'hf_vit', or 'hf_bert'.")
