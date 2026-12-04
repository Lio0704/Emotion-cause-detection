"""Small helpers: seeding, device, config loading, model size."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from torch import nn


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """CUDA if available (Colab / university GPU), otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    """Read the YAML config into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Size of the parameters in megabytes (float32 = 4 bytes)."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 2
