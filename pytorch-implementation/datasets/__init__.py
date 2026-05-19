"""
Synthetic datasets for training demos.

All datasets produce deterministic outputs given a seed, require no external
data downloads, and return standard (input, target) tuples compatible with
the core.GenericTask interface.
"""
from .sequences import CopyTaskDataset, NextTokenDataset, SortingDataset

__all__ = [
    "CopyTaskDataset",
    "NextTokenDataset",
    "SortingDataset",
]
