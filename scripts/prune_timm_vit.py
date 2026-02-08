#!/usr/bin/env python3
"""Prune a timm Vision Transformer model.

End-to-end workflow: load a pretrained timm ViT, register attention heads,
select an importance criterion, optionally accumulate gradients, execute
structural pruning, update attention attributes, and evaluate/save results.

Usage:
    # L1 magnitude pruning (no dataset needed)
    python scripts/prune_timm_vit.py --model_name vit_base_patch16_224 --pruning_ratio 0.5

    # Taylor importance pruning (needs ImageNet)
    python scripts/prune_timm_vit.py --model_name vit_base_patch16_224 \\
        --pruning_type taylor --data_path /path/to/imagenet --taylor_batches 10

    # Prune entire attention heads instead of head dimensions
    python scripts/prune_timm_vit.py --model_name vit_base_patch16_224 \\
        --prune_num_heads --head_pruning_ratio 0.5

    python scripts/prune_timm_vit.py --help
"""

import argparse
import logging
import os
import sys

import torch

# Allow running from the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.loader import load_timm_model, get_example_inputs
from src.models.attention_patch import patched_timm_attention_forward
from src.pruning.head_config import register_timm_heads
from src.pruning.importance import create_importance_estimator, accumulate_gradients
from src.pruning.pruner import create_pruner, execute_pruning, update_attention_attributes
from src.utils.evaluation import validate_model, measure_model_stats, measure_latency

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model_name", default="vit_base_patch16_224", type=str,
                        help="timm model name (default: vit_base_patch16_224)")
    parser.add_argument("--pruning_type", default="l1", type=str,
                        choices=["l1", "l2", "taylor", "hessian", "random"],
                        help="Importance criterion (default: l1)")
    parser.add_argument("--pruning_ratio", default=0.5, type=float,
                        help="Target pruning ratio (default: 0.5)")
    parser.add_argument("--global_pruning", action="store_true",
                        help="Use global channel ranking instead of uniform per-layer ratio")
    parser.add_argument("--prune_num_heads", action="store_true",
                        help="Remove entire attention heads instead of reducing head dimensions")
    parser.add_argument("--head_pruning_ratio", default=0.5, type=float,
                        help="Fraction of heads to remove when --prune_num_heads is set (default: 0.5)")
    parser.add_argument("--bottleneck", action="store_true",
                        help="Only prune internal FFN/attention dimensions (ignore fc2 layers)")
    parser.add_argument("--data_path", default="data/imagenet", type=str,
                        help="Path to ImageNet dataset root (needed for taylor/hessian/test_accuracy)")
    parser.add_argument("--taylor_batches", default=10, type=int,
                        help="Number of calibration batches for Taylor/Hessian importance")
    parser.add_argument("--train_batch_size", default=64, type=int)
    parser.add_argument("--val_batch_size", default=128, type=int)
    parser.add_argument("--use_imagenet_mean_std", action="store_true",
                        help="Use ImageNet mean/std instead of 0.5/0.5")
    parser.add_argument("--test_accuracy", action="store_true",
                        help="Evaluate accuracy before and after pruning (needs ImageNet)")
    parser.add_argument("--save_as", default=None, type=str,
                        help="Path to save the pruned model (e.g., output/pruned_vit.pth)")
    parser.add_argument("--device", default=None, type=str,
                        help="Device override (default: cuda if available, else cpu)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: Load pretrained transformer
    logger.info("Step 1: Loading pretrained model...")
    model = load_timm_model(args.model_name, pretrained=True, device=device)
    example_inputs = get_example_inputs("timm", device=device)
    base_macs, base_params = measure_model_stats(model, example_inputs)
    logger.info("Baseline: %.2f G MACs, %.2f M params", base_macs / 1e9, base_params / 1e6)

    # Patch attention forward for dynamic reshape
    import timm.models.vision_transformer as vit_module
    for m in model.modules():
        if isinstance(m, vit_module.Attention):
            m.forward = patched_timm_attention_forward.__get__(m, vit_module.Attention)

    # Step 2: Register head configuration
    logger.info("Step 2: Registering attention head configuration...")
    num_heads, ignored_layers = register_timm_heads(model, bottleneck=args.bottleneck)

    # Step 3: Choose head pruning strategy
    prune_head_dims = not args.prune_num_heads
    logger.info(
        "Step 3: Strategy — prune_num_heads=%s, prune_head_dims=%s",
        args.prune_num_heads, prune_head_dims,
    )

    # Create importance estimator
    importance = create_importance_estimator(args.pruning_type)

    # Create pruner
    pruner = create_pruner(
        model=model,
        example_inputs=example_inputs,
        importance=importance,
        num_heads=num_heads,
        ignored_layers=ignored_layers,
        pruning_ratio=args.pruning_ratio,
        prune_num_heads=args.prune_num_heads,
        prune_head_dims=prune_head_dims,
        head_pruning_ratio=args.head_pruning_ratio,
        global_pruning=args.global_pruning,
        round_to=1,
    )

    # Step 4: Accumulate gradients (if needed)
    if args.pruning_type in ("taylor", "hessian"):
        logger.info("Step 4: Accumulating gradients for %s importance...", args.pruning_type)
        from src.data.imagenet import prepare_imagenet_loaders
        train_loader, val_loader = prepare_imagenet_loaders(
            args.data_path,
            train_batch_size=args.train_batch_size,
            val_batch_size=args.val_batch_size,
            use_imagenet_mean_std=args.use_imagenet_mean_std,
        )
        accumulate_gradients(
            model, importance, train_loader, device=device, num_batches=args.taylor_batches,
        )
    else:
        logger.info("Step 4: Skipping gradient accumulation (not needed for %s).", args.pruning_type)
        val_loader = None

    # Load val_loader for accuracy testing if needed
    if args.test_accuracy and val_loader is None:
        from src.data.imagenet import prepare_imagenet_loaders
        _, val_loader = prepare_imagenet_loaders(
            args.data_path,
            train_batch_size=args.train_batch_size,
            val_batch_size=args.val_batch_size,
            use_imagenet_mean_std=args.use_imagenet_mean_std,
        )

    # Evaluate original accuracy
    if args.test_accuracy:
        logger.info("Evaluating original model accuracy...")
        acc_ori, loss_ori = validate_model(model, val_loader, device)
        logger.info("Original — Accuracy: %.4f, Loss: %.4f", acc_ori, loss_ori)

    # Step 5: Execute pruning and update attributes
    logger.info("Step 5: Executing pruning...")
    import torch_pruning as tp
    tp.utils.print_tool.before_pruning(model)
    num_pruned = execute_pruning(pruner)
    update_attention_attributes(model, pruner, model_type="timm")
    tp.utils.print_tool.after_pruning(model, do_print=True)

    # Step 6: Evaluate and save
    logger.info("Step 6: Evaluating pruned model...")
    pruned_macs, pruned_params = measure_model_stats(model, example_inputs)

    print("\n" + "=" * 60)
    print("PRUNING SUMMARY")
    print("=" * 60)
    print(f"  Base MACs:    {base_macs / 1e9:.2f} G")
    print(f"  Pruned MACs:  {pruned_macs / 1e9:.2f} G  ({pruned_macs / base_macs * 100:.1f}%)")
    print(f"  Base Params:  {base_params / 1e6:.2f} M")
    print(f"  Pruned Params:{pruned_params / 1e6:.2f} M  ({pruned_params / base_params * 100:.1f}%)")

    if args.test_accuracy:
        acc_pruned, loss_pruned = validate_model(model, val_loader, device)
        print(f"  Original Acc: {acc_ori:.4f}")
        print(f"  Pruned Acc:   {acc_pruned:.4f}  (delta: {acc_pruned - acc_ori:+.4f})")

    # Latency benchmark
    bench_inputs = torch.randn(16, 3, 224, 224).to(device)
    latency_mean, latency_std = measure_latency(model, bench_inputs)
    print(f"  Latency:      {latency_mean:.2f} +/- {latency_std:.2f} ms (batch=16)")
    print("=" * 60)

    # Save
    if args.save_as is not None:
        os.makedirs(os.path.dirname(args.save_as) or ".", exist_ok=True)
        model.zero_grad()
        torch.save(model, args.save_as)
        logger.info("Pruned model saved to %s", args.save_as)

    logger.info("Done.")


if __name__ == "__main__":
    main()
