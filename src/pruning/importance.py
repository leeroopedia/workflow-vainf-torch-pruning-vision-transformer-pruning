"""Importance criterion selection and gradient accumulation.

Supports five importance criteria:
- L1 magnitude (GroupMagnitudeImportance with p=1)
- L2 magnitude (GroupMagnitudeImportance with p=2)
- Taylor first-order (GroupTaylorImportance)
- Hessian diagonal approximation (GroupHessianImportance)
- Random baseline (RandomImportance)

Taylor and Hessian criteria require gradient accumulation over a small
calibration dataset before pruning.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def create_importance_estimator(
    pruning_type: str = "l1",
    group_reduction: str = "mean",
    normalizer: str = "mean",
):
    """Create an importance estimator based on the selected criterion.

    Args:
        pruning_type: One of 'l1', 'l2', 'taylor', 'hessian', 'random'.
        group_reduction: How to aggregate scores across grouped layers.
        normalizer: Score normalization method.

    Returns:
        A torch_pruning importance estimator instance.
    """
    import torch_pruning as tp

    if pruning_type == "l1":
        imp = tp.importance.GroupMagnitudeImportance(
            p=1, group_reduction=group_reduction, normalizer=normalizer
        )
    elif pruning_type == "l2":
        imp = tp.importance.GroupMagnitudeImportance(
            p=2, group_reduction=group_reduction, normalizer=normalizer
        )
    elif pruning_type == "taylor":
        imp = tp.importance.GroupTaylorImportance(
            group_reduction=group_reduction, normalizer=normalizer
        )
    elif pruning_type == "hessian":
        imp = tp.importance.GroupHessianImportance(
            group_reduction=group_reduction, normalizer=normalizer
        )
    elif pruning_type == "random":
        imp = tp.importance.RandomImportance()
    else:
        raise ValueError(
            f"Unknown pruning_type: {pruning_type}. "
            "Expected one of: l1, l2, taylor, hessian, random."
        )

    logger.info("Created importance estimator: %s", type(imp).__name__)
    return imp


def accumulate_gradients(
    model: nn.Module,
    importance,
    data_loader,
    device: str = "cpu",
    num_batches: int = 10,
    output_transform: Optional[callable] = None,
) -> None:
    """Accumulate gradients on calibration data for Taylor/Hessian importance.

    For Taylor importance, gradients are accumulated via standard backprop.
    For Hessian importance, per-sample losses are used to build a diagonal
    Hessian approximation.

    Args:
        model: The model to prune.
        importance: The importance estimator (must be Taylor or Hessian type).
        data_loader: DataLoader providing calibration images and labels.
        device: Device string.
        num_batches: Number of calibration batches to process.
        output_transform: Optional callable to extract logits from model output
            (e.g., ``lambda out: out.logits`` for HuggingFace models).
    """
    import torch_pruning as tp

    is_taylor = isinstance(importance, tp.importance.GroupTaylorImportance)
    is_hessian = isinstance(importance, tp.importance.GroupHessianImportance)

    if not (is_taylor or is_hessian):
        logger.info("Importance type %s does not need gradient accumulation, skipping.", type(importance).__name__)
        return

    model.zero_grad()
    if is_hessian:
        importance.zero_grad()

    logger.info("Accumulating gradients over %d batches for %s...", num_batches, type(importance).__name__)

    for k, (images, labels) in enumerate(data_loader):
        if k >= num_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        output = model(images)

        if output_transform is not None:
            output = output_transform(output)

        if is_hessian:
            loss = torch.nn.functional.cross_entropy(output, labels, reduction="none")
            for sample_loss in loss:
                model.zero_grad()
                sample_loss.backward(retain_graph=True)
                importance.accumulate_grad(model)
        else:
            loss = torch.nn.functional.cross_entropy(output, labels)
            loss.backward()

        if (k + 1) % 5 == 0:
            logger.info("  Processed %d / %d batches", k + 1, num_batches)

    logger.info("Gradient accumulation complete.")
