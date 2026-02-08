#!/usr/bin/env python3
"""Prune a HuggingFace BERT model by removing entire attention heads.

Demonstrates the head-count pruning strategy on BERT, which uses separate
query/key/value projections per attention layer.

Usage:
    python scripts/prune_hf_bert.py --model_name bert-base-uncased
    python scripts/prune_hf_bert.py --pruning_ratio 0.3 --head_pruning_ratio 0.5
    python scripts/prune_hf_bert.py --help
"""

import argparse
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.loader import load_hf_bert_model
from src.pruning.head_config import register_hf_bert_heads
from src.pruning.importance import create_importance_estimator
from src.pruning.pruner import create_pruner, execute_pruning, update_attention_attributes
from src.utils.evaluation import measure_model_stats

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
    parser.add_argument("--model_name", default="bert-base-uncased", type=str,
                        help="HuggingFace BERT model name (default: bert-base-uncased)")
    parser.add_argument("--pruning_type", default="l2", type=str,
                        choices=["l1", "l2", "random"],
                        help="Importance criterion (default: l2)")
    parser.add_argument("--pruning_ratio", default=0.5, type=float,
                        help="Target pruning ratio (default: 0.5)")
    parser.add_argument("--head_pruning_ratio", default=0.5, type=float,
                        help="Fraction of attention heads to remove (default: 0.5)")
    parser.add_argument("--save_as", default=None, type=str,
                        help="Path to save pruned model")
    parser.add_argument("--device", default=None, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: Load model
    logger.info("Step 1: Loading BERT model...")
    model = load_hf_bert_model(args.model_name, device=device)

    # Build example inputs for BERT
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    hf_inputs = tokenizer("Hello, my dog is cute", return_tensors="pt")
    example_inputs = {k: v.to(device) for k, v in hf_inputs.items()}

    base_macs, base_params = measure_model_stats(model, example_inputs)
    logger.info("Baseline: %.2f M MACs, %.2f M params", base_macs / 1e6, base_params / 1e6)

    # Step 2: Register heads
    logger.info("Step 2: Registering attention head configuration...")
    num_heads, ignored_layers = register_hf_bert_heads(model)

    # Step 3: BERT uses head-count pruning
    logger.info("Step 3: Using head-count pruning strategy for BERT.")
    importance = create_importance_estimator(args.pruning_type)

    pruner = create_pruner(
        model=model,
        example_inputs=example_inputs,
        importance=importance,
        num_heads=num_heads,
        ignored_layers=ignored_layers,
        pruning_ratio=args.pruning_ratio,
        prune_num_heads=True,
        prune_head_dims=False,
        head_pruning_ratio=args.head_pruning_ratio,
        output_transform=lambda out: out.pooler_output.sum(),
    )

    # Step 4: No gradient accumulation needed for magnitude-based pruning
    logger.info("Step 4: Skipping gradient accumulation (magnitude-based).")

    # Step 5: Execute pruning
    logger.info("Step 5: Executing pruning...")
    execute_pruning(pruner)
    update_attention_attributes(model, pruner, model_type="hf_bert")

    # Step 6: Evaluate
    logger.info("Step 6: Evaluating pruned model...")

    # Verify the model still runs
    test_output = model(**example_inputs)
    logger.info("Forward pass succeeded with pruned model.")

    pruned_macs, pruned_params = measure_model_stats(model, example_inputs)

    print("\n" + "=" * 60)
    print("PRUNING SUMMARY (BERT)")
    print("=" * 60)
    print(f"  Base MACs:    {base_macs / 1e6:.2f} M")
    print(f"  Pruned MACs:  {pruned_macs / 1e6:.2f} M  ({pruned_macs / base_macs * 100:.1f}%)")
    print(f"  Base Params:  {base_params / 1e6:.2f} M")
    print(f"  Pruned Params:{pruned_params / 1e6:.2f} M  ({pruned_params / base_params * 100:.1f}%)")
    print("=" * 60)

    if args.save_as is not None:
        os.makedirs(os.path.dirname(args.save_as) or ".", exist_ok=True)
        model.zero_grad()
        torch.save(model, args.save_as)
        logger.info("Pruned model saved to %s", args.save_as)

    logger.info("Done.")


if __name__ == "__main__":
    main()
