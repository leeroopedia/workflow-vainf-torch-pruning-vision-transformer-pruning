"""Pruning configuration and execution for Vision Transformers."""

from src.pruning.head_config import register_timm_heads, register_hf_vit_heads, register_hf_bert_heads
from src.pruning.importance import create_importance_estimator
from src.pruning.pruner import create_pruner, execute_pruning, update_attention_attributes
