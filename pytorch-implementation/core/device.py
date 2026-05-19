"""
Device management utilities.

Provides automatic detection of the best available device (CUDA > MPS > CPU)
and helper functions to move tensors/models to the target device.
"""
import torch


def get_device(device: str | None = None) -> torch.device:
    """
    Resolve the best available device.

    Args:
        device: Explicit device string ('cuda', 'mps', 'cpu').
                If None, auto-detects the best available.

    Returns:
        torch.device instance ready for use.
    """
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(obj, device: torch.device):
    """
    Move a tensor, model, or dict/tuple of tensors to the specified device.

    Handles common batch formats: dict of tensors, tuple of tensors,
    or a single tensor/module.
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, torch.nn.Module):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [to_device(v, device) for v in obj]
        return type(obj)(moved)
    return obj
