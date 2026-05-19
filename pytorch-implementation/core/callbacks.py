"""
Callback system for the training loop.

Callbacks receive events at key moments (epoch start/end, batch start/end)
and can modify trainer behavior (e.g., early stopping, checkpointing).
"""
import torch
import torch.nn as nn
from pathlib import Path
from typing import Any


class Callback:
    """Base callback class. Override any method to hook into the training loop."""

    def on_train_begin(self, trainer, task):
        pass

    def on_train_end(self, trainer, task):
        pass

    def on_epoch_begin(self, trainer, task, epoch: int):
        pass

    def on_epoch_end(self, trainer, task, epoch: int, logs: dict):
        pass

    def on_batch_begin(self, trainer, task, batch_idx: int):
        pass

    def on_batch_end(self, trainer, task, batch_idx: int, logs: dict):
        pass

    def on_validation_begin(self, trainer, task):
        pass

    def on_validation_end(self, trainer, task, logs: dict):
        pass


class EarlyStopping(Callback):
    """
    Stop training when a monitored metric has stopped improving.

    Args:
        monitor: Metric name to watch (e.g., 'val_loss').
        patience: Number of epochs with no improvement before stopping.
        min_delta: Minimum change to qualify as an improvement.
        mode: 'min' for loss-like metrics, 'max' for accuracy-like metrics.
    """

    def __init__(self, monitor: str = "val_loss", patience: int = 10,
                 min_delta: float = 1e-4, mode: str = "min"):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.counter = 0
        self.should_stop = False

    def on_epoch_end(self, trainer, task, epoch: int, logs: dict):
        current = logs.get(self.monitor)
        if current is None:
            return

        if self.mode == "min":
            improved = current < self.best - self.min_delta
        else:
            improved = current > self.best + self.min_delta

        if improved:
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"[EarlyStopping] No improvement for {self.patience} epochs. Stopping.")


class ModelCheckpoint(Callback):
    """
    Save model weights when a monitored metric improves.

    Args:
        filepath: Path to save the checkpoint file.
        monitor: Metric name to watch.
        save_best_only: If True, only save when metric improves.
        mode: 'min' or 'max'.
    """

    def __init__(self, filepath: str = "best_model.pt", monitor: str = "val_loss",
                 save_best_only: bool = True, mode: str = "min"):
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")

    def on_epoch_end(self, trainer, task, epoch: int, logs: dict):
        current = logs.get(self.monitor)
        if current is None:
            return

        if self.save_best_only:
            if self.mode == "min":
                improved = current < self.best
            else:
                improved = current > self.best
            if not improved:
                return
            self.best = current

        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(task.model.state_dict(), self.filepath)
        print(f"[Checkpoint] Saved model (epoch {epoch + 1}, {self.monitor}={current:.4f})")


class LRSchedulerCallback(Callback):
    """
    Wrap any torch.optim.lr_scheduler and step it each epoch.

    Args:
        scheduler_class: A lr_scheduler class (e.g., torch.optim.lr_scheduler.StepLR).
        scheduler_kwargs: Dict of kwargs passed to the scheduler constructor.
    """

    def __init__(self, scheduler_class, scheduler_kwargs: dict | None = None):
        self.scheduler_class = scheduler_class
        self.scheduler_kwargs = scheduler_kwargs or {}
        self.scheduler = None

    def on_train_begin(self, trainer, task):
        self.scheduler = self.scheduler_class(
            task.optimizer, **self.scheduler_kwargs
        )

    def on_epoch_end(self, trainer, task, epoch: int, logs: dict):
        if self.scheduler is not None:
            self.scheduler.step()


class GradientClipCallback(Callback):
    """
    Clip gradients by norm after each backward pass.

    Args:
        max_norm: Maximum gradient norm.
        norm_type: Type of norm (default: 2).
    """

    def __init__(self, max_norm: float = 1.0, norm_type: float = 2.0):
        self.max_norm = max_norm
        self.norm_type = norm_type

    def on_batch_end(self, trainer, task, batch_idx: int, logs: dict):
        nn.utils.clip_grad_norm_(
            task.model.parameters(), self.max_norm, self.norm_type
        )


class ProgressBarCallback(Callback):
    """
    Display a tqdm progress bar for each epoch.

    Requires tqdm to be installed. Falls back to simple print if unavailable.
    """

    def __init__(self):
        self._pbar = None
        self._has_tqdm = True
        try:
            from tqdm import tqdm
        except ImportError:
            self._has_tqdm = False

    def on_epoch_begin(self, trainer, task, epoch: int):
        if self._has_tqdm:
            from tqdm import tqdm
            total = len(trainer._current_train_loader)
            self._pbar = tqdm(total=total, desc=f"Epoch {epoch + 1}/{trainer.max_epochs}")

    def on_batch_end(self, trainer, task, batch_idx: int, logs: dict):
        if self._pbar is not None:
            loss = logs.get("loss", 0)
            self._pbar.set_postfix(loss=f"{loss:.4f}")
            self._pbar.update(1)

    def on_epoch_end(self, trainer, task, epoch: int, logs: dict):
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None
