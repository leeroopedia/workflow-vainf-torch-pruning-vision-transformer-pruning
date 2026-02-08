#!/usr/bin/env python3
"""Prune a HuggingFace Vision Transformer (ViT) model.

End-to-end workflow: load a pretrained HuggingFace ViT, register attention
heads, select an importance criterion, optionally accumulate gradients,
execute structural pruning, update attention attributes, and evaluate/save.

Usage:
    # L1 magnitude pruning (no dataset needed)
    python scripts/prune_hf_vit.py --model_name google/vit-base-patch16-224

    # Taylor importance pruning (needs ImageNet)
    python scripts/prune_hf_vit.py --model_name google/vit-base-patch16-224 \\
        --pruning_type taylor --data_path /path/to/imagenet

    python scripts/prune_hf_vit.py --help
"""

import argparse
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.loader import load_hf_vit_model, get_example_inputs
from src.pruning.head_config import register_hf_vit_heads
from src.pruning.importance import create_importance_estimator, accumulate_gradients
from src.pruning.pruner import create_pruner, execute_pruning, update_attention_attributes
from src.utils.evaluation import validate_model, measure_model_stats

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
    parser.add_argument("--model_name", default="google/vit-base-patch16-224", type=str,
                        help="HuggingFace model name (default: google/vit-base-patch16-224)")
    parser.add_argument("--pruning_type", default="l1", type=str,
                        choices=["l1", "l2", "taylor", "random"],
                        help="Importance criterion (default: l1)")
    parser.add_argument("--pruning_ratio", default=0.5, type=float,
                        help="Target pruning ratio (default: 0.5)")
    parser.add_argument("--global_pruning", action="store_true",
                        help="Use global channel ranking")
    parser.add_argument("--prune_num_heads", action="store_true",
                        help="Remove entire attention heads")
    parser.add_argument("--head_pruning_ratio", default=0.5, type=float,
                        help="Head removal ratio when --prune_num_heads is set")
    parser.add_argument("--bottleneck", action="store_true",
                        help="Only prune internal dimensions")
    parser.add_argument("--data_path", default="data/imagenet", type=str,
                        help="ImageNet root (needed for taylor/test_accuracy)")
    parser.add_argument("--taylor_batches", default=10, type=int,
                        help="Calibration batches for Taylor importance")
    parser.add_argument("--train_batch_size", default=64, type=int)
    parser.add_argument("--val_batch_size", default=128, type=int)
    parser.add_argument("--test_accuracy", action="store_true",
                        help="Evaluate accuracy before and after pruning")
    parser.add_argument("--save_as", default=None, type=str,
                        help="Path to save pruned model")
    parser.add_argument("--device", default=None, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: Load pretrained transformer
    logger.info("Step 1: Loading pretrained HuggingFace ViT...")
    model = load_hf_vit_model(args.model_name, device=device)
    example_inputs = get_example_inputs("hf_vit", device=device)
    base_macs, base_params = measure_model_stats(model, example_inputs)
    logger.info("Baseline: %.2f G MACs, %.2f M params", base_macs / 1e9, base_params / 1e6)

    # Step 2: Register head configuration
    logger.info("Step 2: Registering attention head configuration...")
    num_heads, ignored_layers = register_hf_vit_heads(model, bottleneck=args.bottleneck)

    # Step 3: Head pruning strategy
    prune_head_dims = not args.prune_num_heads
    logger.info("Step 3: prune_num_heads=%s, prune_head_dims=%s", args.prune_num_heads, prune_head_dims)

    # Create importance and pruner
    importance = create_importance_estimator(args.pruning_type)

    # HuggingFace ViT wraps output in a dataclass with .logits
    output_transform = lambda out: out.logits.sum()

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
        output_transform=output_transform,
    )

    # Step 4: Accumulate gradients
    val_loader = None
    if args.pruning_type == "taylor":
        logger.info("Step 4: Accumulating gradients...")
        from src.data.imagenet import prepare_imagenet_loaders
        train_loader, val_loader = prepare_imagenet_loaders(
            args.data_path,
            train_batch_size=args.train_batch_size,
            val_batch_size=args.val_batch_size,
        )
        accumulate_gradients(
            model, importance, train_loader, device=device,
            num_batches=args.taylor_batches,
            output_transform=lambda out: out.logits,
        )
    else:
        logger.info("Step 4: Skipping gradient accumulation.")

    if args.test_accuracy and val_loader is None:
        from src.data.imagenet import prepare_imagenet_loaders
        _, val_loader = prepare_imagenet_loaders(
            args.data_path, val_batch_size=args.val_batch_size,
        )

    if args.test_accuracy:
        logger.info("Evaluating original model...")
        acc_ori, loss_ori = validate_model(
            model, val_loader, device, output_transform=lambda out: out.logits,
        )
        logger.info("Original — Accuracy: %.4f, Loss: %.4f", acc_ori, loss_ori)

    # Step 5: Execute pruning
    logger.info("Step 5: Executing pruning...")
    execute_pruning(pruner)
    update_attention_attributes(model, pruner, model_type="hf_vit")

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
        acc_pruned, loss_pruned = validate_model(
            model, val_loader, device, output_transform=lambda out: out.logits,
        )
        print(f"  Original Acc: {acc_ori:.4f}")
        print(f"  Pruned Acc:   {acc_pruned:.4f}  (delta: {acc_pruned - acc_ori:+.4f})")
    print("=" * 60)

    if args.save_as is not None:
        os.makedirs(os.path.dirname(args.save_as) or ".", exist_ok=True)
        model.zero_grad()
        torch.save(model, args.save_as)
        logger.info("Pruned model saved to %s", args.save_as)

    logger.info("Done.")


if __name__ == "__main__":
    main()
