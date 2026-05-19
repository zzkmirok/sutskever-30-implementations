"""
Metrics for tracking training and evaluation performance.

All metrics follow the reset() -> update() -> compute() protocol.
Clone via .clone() to create independent copies for train/val/test phases.
"""
import copy
from abc import ABC, abstractmethod

import torch


class BaseMetric(ABC):
    """
    Abstract base class for all metrics.

    Subclasses implement update() to accumulate batch statistics
    and compute() to return the final scalar value.
    """

    @abstractmethod
    def reset(self):
        """Reset internal counters to zero."""
        pass

    @abstractmethod
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """Accumulate statistics from a single batch."""
        pass

    @abstractmethod
    def compute(self) -> float:
        """Compute the metric value from accumulated statistics."""
        pass

    def clone(self) -> "BaseMetric":
        """Create an independent copy with counters reset."""
        new = copy.deepcopy(self)
        new.reset()
        return new


class AccuracyMetric(BaseMetric):
    """
    Classification accuracy from logits or class indices.

    Expects preds of shape (B, num_classes) and targets of shape (B,).
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        with torch.no_grad():
            predicted = preds.argmax(dim=-1)
            self.correct += (predicted == targets).sum().item()
            self.total += targets.numel()

    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        return self.correct / self.total


class PerplexityMetric(BaseMetric):
    """
    Perplexity metric for language models.

    Accumulates cross-entropy loss and computes exp(avg_loss).
    Expects preds of shape (B, seq_len, vocab_size) or already-computed loss.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_loss = 0.0
        self.total_tokens = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds: (B, seq_len, vocab_size) logits or (B, vocab_size) logits
            targets: (B, seq_len) or (B,) token indices
        """
        with torch.no_grad():
            if preds.dim() == 3:
                # (B, seq_len, vocab) -> (B*seq_len, vocab)
                B, S, V = preds.shape
                loss = torch.nn.functional.cross_entropy(
                    preds.reshape(-1, V), targets.reshape(-1), reduction="sum"
                )
                self.total_tokens += targets.numel()
            else:
                loss = torch.nn.functional.cross_entropy(
                    preds, targets, reduction="sum"
                )
                self.total_tokens += targets.numel()
            self.total_loss += loss.item()

    def compute(self) -> float:
        if self.total_tokens == 0:
            return float("inf")
        avg_loss = self.total_loss / self.total_tokens
        return torch.exp(torch.tensor(avg_loss)).item()


class MSEMetric(BaseMetric):
    """
    Mean Squared Error metric for regression tasks.

    Expects preds and targets of the same shape.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_se = 0.0
        self.total_count = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        with torch.no_grad():
            self.total_se += ((preds - targets) ** 2).sum().item()
            self.total_count += targets.numel()

    def compute(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.total_se / self.total_count
