"""Unified deterministic seeding across Python, NumPy, and PyTorch (when installed)."""

from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    """Fix random seeds across standard libraries for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
