# Vision Transformer Pruning

> Structurally prune Vision Transformers (ViT, DeiT, Swin, BERT) with coordinated attention head management using Torch-Pruning.

## Overview

### What is this?

This workflow compresses Vision Transformer models by physically removing redundant attention heads or reducing head embedding dimensions. Unlike weight masking (which sets values to zero), structural pruning shrinks the model's architecture, directly reducing memory usage, parameter count, and inference latency.

### Why use this?

Vision Transformers are powerful but expensive. A ViT-Base model has 86M parameters and requires 17.6G MACs per image. Deploying such models on edge devices, mobile phones, or in latency-sensitive applications is impractical without compression. This workflow provides a principled way to reduce model size by 30-60% with manageable accuracy loss that can be recovered through fine-tuning.

### When to use this?

Use this workflow when you need to:

- Deploy a pretrained ViT/DeiT/BERT to a resource-constrained environment
- Reduce inference cost for a serving pipeline
- Create a smaller student model as a starting point for knowledge distillation
- Explore accuracy-efficiency trade-offs for a specific transformer architecture

**Example use cases:**
- Compress `vit_base_patch16_224` from 86M to 43M parameters for mobile deployment
- Remove 50% of BERT attention heads while retaining most downstream task performance
- Prepare a pruned ViT for fine-tuning on a domain-specific image classification task

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.12+
- A pretrained model from [timm](https://github.com/huggingface/pytorch-image-models) or [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- (Optional) ImageNet dataset for gradient-based importance or accuracy evaluation
- (Optional) CUDA-capable GPU for faster pruning and benchmarking

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vainf-torch-pruning-vision-transformer-pruning.git
cd workflow-vainf-torch-pruning-vision-transformer-pruning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Prune a timm ViT with L1 magnitude importance (no dataset needed)
python scripts/prune_timm_vit.py --model_name vit_base_patch16_224 --pruning_ratio 0.5

# Prune a HuggingFace ViT
python scripts/prune_hf_vit.py --model_name google/vit-base-patch16-224 --pruning_ratio 0.5

# Prune BERT attention heads
python scripts/prune_hf_bert.py --model_name bert-base-uncased --head_pruning_ratio 0.5
```

---

## Project Structure

```
workflow-vainf-torch-pruning-vision-transformer-pruning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pruning hyperparameters
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── loader.py             # Load timm, HF ViT, or HF BERT models
│   │   └── attention_patch.py    # Dynamic reshape patch for timm attention
│   ├── pruning/
│   │   ├── __init__.py
│   │   ├── head_config.py        # Register num_heads for Q/K/V projections
│   │   ├── importance.py         # Importance criterion selection & gradient accumulation
│   │   └── pruner.py             # Pruner creation, execution, attribute updates
│   ├── data/
│   │   ├── __init__.py
│   │   └── imagenet.py           # ImageNet DataLoader preparation
│   └── utils/
│       ├── __init__.py
│       └── evaluation.py         # Accuracy, MACs, latency measurement
├── scripts/
│   ├── prune_timm_vit.py         # Entry point: prune timm ViT models
│   ├── prune_hf_vit.py           # Entry point: prune HuggingFace ViT models
│   └── prune_hf_bert.py          # Entry point: prune HuggingFace BERT models
└── tests/
    ├── __init__.py
    └── test_imports.py           # Smoke tests for package structure
```

**Why this structure?** The workflow separates concerns into four domains:

- **models/** — Model loading and architecture-specific patches (decoupled from pruning logic)
- **pruning/** — All pruning-related code: head registration, importance criteria, pruner orchestration
- **data/** — Dataset loading (only ImageNet for now, easily extensible)
- **utils/** — Evaluation and benchmarking utilities

Each entry point in `scripts/` composes these modules into a complete workflow for a specific model family.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--pruning_type` | Importance criterion: `l1`, `l2`, `taylor`, `hessian`, `random` | `l1` |
| `--pruning_ratio` | Fraction of channels/dimensions to remove (0.0–1.0) | `0.5` |
| `--prune_num_heads` | Remove entire attention heads (vs. reducing head dimensions) | `false` |
| `--prune_head_dims` | Reduce embedding dimension per head (default when `prune_num_heads` is off) | `true` |
| `--head_pruning_ratio` | Fraction of heads to remove (only with `--prune_num_heads`) | `0.5` |
| `--global_pruning` | Rank all channels globally instead of uniform per-layer ratio | `false` |
| `--bottleneck` | Only prune internal FFN/attention dimensions | `false` |
| `--taylor_batches` | Number of calibration batches for Taylor/Hessian importance | `10` |

### Head Pruning Strategies

There are two complementary approaches to pruning transformer attention:

| Strategy | Flag | Effect | Best for |
|----------|------|--------|----------|
| **Head dimension pruning** | `--prune_head_dims` (default) | Reduces each head's embedding dimension (e.g., 64 → 32) | Fine-grained compression |
| **Head count pruning** | `--prune_num_heads` | Removes entire heads (e.g., 12 → 6) | When head_dim must stay fixed (e.g., RoPE) |

### Importance Criteria

| Criterion | Dataset needed? | Description |
|-----------|----------------|-------------|
| `l1` | No | L1 norm of weight magnitudes |
| `l2` | No | L2 norm of weight magnitudes |
| `taylor` | Yes (calibration) | First-order Taylor expansion: \|w * dw\| |
| `hessian` | Yes (calibration) | Diagonal Hessian approximation: w² * E[grad²] |
| `random` | No | Random baseline for comparison |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

1. **Load pretrained transformer** — Load from timm or HuggingFace; measure baseline MACs/params
2. **Register head configuration** — Build the `num_heads` dictionary mapping Q/K/V layers to head counts
3. **Choose head pruning strategy** — Decide between head-dim pruning and head-count pruning
4. **Accumulate gradients** (optional) — Run forward-backward on calibration data for Taylor/Hessian importance
5. **Execute pruning and update attributes** — Run the pruner, then fix `num_heads`/`head_dim`/`all_head_size`
6. **Evaluate and save** — Measure pruned MACs/params, optionally evaluate accuracy, save model

### Advanced Options

```bash
# Taylor importance with ImageNet calibration
python scripts/prune_timm_vit.py \
    --model_name vit_base_patch16_224 \
    --pruning_type taylor \
    --data_path /path/to/imagenet \
    --taylor_batches 10 \
    --pruning_ratio 0.5 \
    --test_accuracy \
    --save_as output/pruned_vit_taylor.pth

# Global pruning (ranks channels across all layers together)
python scripts/prune_timm_vit.py \
    --model_name deit_base_patch16_224 \
    --global_pruning \
    --pruning_ratio 0.3

# Head-count pruning (remove entire heads)
python scripts/prune_timm_vit.py \
    --model_name vit_base_patch16_224 \
    --prune_num_heads \
    --head_pruning_ratio 0.5

# Bottleneck pruning (only prune internal FFN dimensions)
python scripts/prune_hf_vit.py \
    --model_name google/vit-base-patch16-224 \
    --bottleneck \
    --pruning_ratio 0.5
```

### Fine-tuning After Pruning

After pruning, accuracy can be recovered by fine-tuning on the original training data. The upstream [Torch-Pruning repository](https://github.com/VainF/Torch-Pruning/tree/master/examples/transformers) provides a full ImageNet fine-tuning script. A typical recipe:

```bash
# 1. Prune and save
python scripts/prune_timm_vit.py --save_as output/pruned_vit.pth --pruning_ratio 0.5

# 2. Fine-tune (using upstream finetune.py or your own training loop)
#    Load the pruned model with torch.load("output/pruned_vit.pth")
#    Train with standard SGD/AdamW on ImageNet for 30-90 epochs
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints, docstrings with Args/Returns sections, and standard `logging` throughout. No external linting configuration is enforced.

---

## References

- [Torch-Pruning](https://github.com/VainF/Torch-Pruning) — Structural pruning framework for PyTorch
- [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900) — The dependency graph algorithm underlying Torch-Pruning
- [Isomorphic Pruning for Vision Models](https://arxiv.org/abs/2407.04616) — Isomorphic pruning extension
- [timm (PyTorch Image Models)](https://github.com/huggingface/pytorch-image-models) — ViT, DeiT, and other vision model implementations
- [HuggingFace Transformers](https://github.com/huggingface/transformers) — ViT and BERT model implementations

---

## License

This project is provided under the MIT License. The underlying [Torch-Pruning](https://github.com/VainF/Torch-Pruning) library is also MIT licensed.
