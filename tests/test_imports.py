"""Smoke tests to verify imports and basic module structure."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_src_package_imports():
    """Verify the src package and subpackages are importable."""
    import src
    import src.models
    import src.pruning
    import src.data
    import src.utils


def test_importance_estimator_creation():
    """Verify importance estimators can be instantiated."""
    from src.pruning.importance import create_importance_estimator

    for kind in ("l1", "l2", "taylor", "hessian", "random"):
        imp = create_importance_estimator(kind)
        assert imp is not None, f"Failed to create {kind} importance estimator"


def test_example_inputs_vision():
    """Verify example input generation for vision models."""
    from src.models.loader import get_example_inputs

    inputs = get_example_inputs("timm", device="cpu", batch_size=2)
    assert inputs.shape == (2, 3, 224, 224)

    inputs = get_example_inputs("hf_vit", device="cpu", batch_size=1)
    assert inputs.shape == (1, 3, 224, 224)
