"""
Utility functions: seed management, model summary, common helpers.
"""
import random

import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def model_summary(model: torch.nn.Module) -> str:
    """
    Generate a concise summary of model architecture and parameter counts.

    Returns:
        Formatted string with layer names, shapes, and total parameters.
    """
    lines = []
    total_params = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
        lines.append(f"  {name:40s} {str(list(param.shape)):20s} ({param.numel():,})")

    header = f"{'Parameter':40s} {'Shape':20s} Count"
    separator = "-" * 70
    footer = (f"\nTotal parameters: {total_params:,}\n"
              f"Trainable parameters: {trainable_params:,}\n"
              f"Non-trainable parameters: {total_params - trainable_params:,}")

    return "\n".join([header, separator] + lines + [separator, footer])


def count_parameters(model: torch.nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
