"""
GenericTask: a model + optimizer + loss + metrics bundle.

Replaces the old SentimentTask with a flexible interface that handles
any batch format and any model type.
"""
import torch
import torch.nn as nn
from typing import Type, Callable

from .metrics import BaseMetric
from .device import get_device, to_device


def _default_unpack(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Unpack a batch into (inputs, targets).

    Supports:
        - tuple/list: (x, y)
        - dict with 'x' and 'y' keys
    """
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    if isinstance(batch, dict):
        return batch["x"], batch["y"]
    raise ValueError(f"Cannot unpack batch of type {type(batch)}. "
                     "Provide a custom unpack_fn.")


class GenericTask:
    """
    Encapsulates model, optimizer, loss function, and metrics for training.

    Args:
        model: The nn.Module to train.
        loss_fn: Loss function (e.g., nn.CrossEntropyLoss()).
        optimizer_class: Optimizer class (default: Adam).
        optimizer_params: Dict of optimizer hyperparameters.
        metrics: List of BaseMetric instances for evaluation.
        device: Device string or None for auto-detection.
        unpack_fn: Callable to extract (inputs, targets) from a batch.
                   Default handles tuples and dicts.
        max_grad_norm: If set, clip gradients to this norm during training.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer_class: Type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_params: dict | None = None,
        metrics: list[BaseMetric] | None = None,
        device: str | None = None,
        unpack_fn: Callable | None = None,
        max_grad_norm: float | None = None,
    ):
        self.device = get_device(device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer_class(
            self.model.parameters(), **(optimizer_params or {"lr": 1e-3})
        )
        self.unpack_fn = unpack_fn or _default_unpack
        self.max_grad_norm = max_grad_norm

        # Create separate metric sets for train/val/test
        metrics = metrics or []
        self.train_metrics = [m.clone() for m in metrics]
        self.val_metrics = [m.clone() for m in metrics]
        self.test_metrics = [m.clone() for m in metrics]

    def training_step(self, batch) -> dict:
        """
        Execute one training step: forward, loss, backward, optimizer step.

        Returns:
            dict with 'loss' (float) key.
        """
        self.model.train()
        inputs, targets = self.unpack_fn(batch)
        inputs = to_device(inputs, self.device)
        targets = to_device(targets, self.device)

        self.optimizer.zero_grad()
        preds = self.model(inputs)
        loss = self.loss_fn(preds, targets)
        loss.backward()

        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        self.optimizer.step()

        for m in self.train_metrics:
            m.update(preds.detach(), targets)

        return {"loss": loss.item()}

    @torch.no_grad()
    def validation_step(self, batch) -> dict:
        """
        Execute one validation step (no gradients, no optimizer).

        Returns:
            dict with 'loss' (float) key.
        """
        self.model.eval()
        inputs, targets = self.unpack_fn(batch)
        inputs = to_device(inputs, self.device)
        targets = to_device(targets, self.device)

        preds = self.model(inputs)
        loss = self.loss_fn(preds, targets)

        for m in self.val_metrics:
            m.update(preds, targets)

        return {"loss": loss.item()}

    @torch.no_grad()
    def test_step(self, batch) -> dict:
        """Execute one test step."""
        self.model.eval()
        inputs, targets = self.unpack_fn(batch)
        inputs = to_device(inputs, self.device)
        targets = to_device(targets, self.device)

        preds = self.model(inputs)
        loss = self.loss_fn(preds, targets)

        for m in self.test_metrics:
            m.update(preds, targets)

        return {"loss": loss.item()}

    def reset_metrics(self, phase: str = "train"):
        """Reset metrics for the given phase ('train', 'val', or 'test')."""
        metrics = getattr(self, f"{phase}_metrics")
        for m in metrics:
            m.reset()

    def compute_metrics(self, phase: str = "train") -> dict:
        """Compute all metrics for the given phase, return as name->value dict."""
        metrics = getattr(self, f"{phase}_metrics")
        return {type(m).__name__: m.compute() for m in metrics}

    def save_checkpoint(self, path: str):
        """Save model weights to disk."""
        torch.save(self.model.state_dict(), path)

    def load_checkpoint(self, path: str):
        """Load model weights from disk."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
