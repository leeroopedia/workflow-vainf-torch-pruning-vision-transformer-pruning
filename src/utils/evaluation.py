"""Model evaluation and performance measurement utilities."""

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def validate_model(
    model: nn.Module,
    val_loader,
    device: str = "cpu",
    output_transform: Optional[callable] = None,
) -> Tuple[float, float]:
    """Evaluate model accuracy and loss on a validation set.

    Args:
        model: Model to evaluate.
        val_loader: Validation DataLoader.
        device: Device string.
        output_transform: Optional callable to extract logits from model output.

    Returns:
        Tuple of (accuracy, average_loss).
    """
    model.eval()
    correct = 0
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            if output_transform is not None:
                output = output_transform(output)
            total_loss += torch.nn.functional.cross_entropy(output, labels, reduction="sum").item()
            _, predicted = torch.max(output, 1)
            correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = correct / total_samples if total_samples > 0 else 0.0
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    return accuracy, avg_loss


def measure_model_stats(
    model: nn.Module,
    example_inputs: torch.Tensor,
) -> Tuple[float, int]:
    """Measure MACs and parameter count for a model.

    Args:
        model: Target model.
        example_inputs: Dummy inputs for tracing.

    Returns:
        Tuple of (macs, num_params).
    """
    import torch_pruning as tp

    macs, params = tp.utils.count_ops_and_params(model, example_inputs)
    return macs, params


def measure_latency(
    model: nn.Module,
    example_inputs: torch.Tensor,
    repeat: int = 300,
    warmup: int = 50,
) -> Tuple[float, float]:
    """Benchmark inference latency.

    Args:
        model: Target model.
        example_inputs: Input tensor for benchmarking.
        repeat: Number of timed forward passes.
        warmup: Number of warmup passes.

    Returns:
        Tuple of (mean_latency_ms, std_latency_ms).
    """
    import torch_pruning as tp

    mean_ms, std_ms = tp.utils.benchmark.measure_latency(
        model, example_inputs=example_inputs, repeat=repeat, warmup=warmup,
    )
    return mean_ms, std_ms
