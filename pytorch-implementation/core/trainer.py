"""
MyTrainer: orchestrates the training loop with callbacks and history tracking.

Usage:
    task = GenericTask(model, loss_fn, metrics=[AccuracyMetric()])
    trainer = MyTrainer(max_epochs=50, callbacks=[EarlyStopping()])
    trainer.fit(task, train_loader, val_loader)
    print(trainer.history)
"""
from torch.utils.data import DataLoader

from .task import GenericTask
from .callbacks import Callback, EarlyStopping


class MyTrainer:
    """
    Training loop orchestrator with callback support.

    Args:
        max_epochs: Maximum number of training epochs.
        callbacks: List of Callback instances (EarlyStopping, ModelCheckpoint, etc.).
        verbose: If True, print epoch summaries.
    """

    def __init__(
        self,
        max_epochs: int = 100,
        callbacks: list[Callback] | None = None,
        verbose: bool = True,
    ):
        self.max_epochs = max_epochs
        self.callbacks = callbacks or []
        self.verbose = verbose
        self.history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
        }
        self._current_train_loader: DataLoader | None = None

    def fit(
        self,
        task: GenericTask,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ):
        """
        Run the full training loop.

        Args:
            task: A GenericTask wrapping model, optimizer, loss, and metrics.
            train_loader: DataLoader for training data.
            val_loader: Optional DataLoader for validation data.
        """
        self._current_train_loader = train_loader
        self._fire("on_train_begin", task)

        for epoch in range(self.max_epochs):
            self._fire("on_epoch_begin", task, epoch)

            # --- Training phase ---
            task.reset_metrics("train")
            total_train_loss = 0.0
            num_train_batches = 0

            for batch_idx, batch in enumerate(train_loader):
                self._fire("on_batch_begin", task, batch_idx)
                step_logs = task.training_step(batch)
                total_train_loss += step_logs["loss"]
                num_train_batches += 1
                self._fire("on_batch_end", task, batch_idx, step_logs)

            avg_train_loss = total_train_loss / max(num_train_batches, 1)

            # --- Validation phase ---
            avg_val_loss = 0.0
            if val_loader is not None:
                self._fire("on_validation_begin", task)
                task.reset_metrics("val")
                total_val_loss = 0.0
                num_val_batches = 0

                for batch in val_loader:
                    step_logs = task.validation_step(batch)
                    total_val_loss += step_logs["loss"]
                    num_val_batches += 1

                avg_val_loss = total_val_loss / max(num_val_batches, 1)
                val_metrics = task.compute_metrics("val")
                self._fire("on_validation_end", task, {"val_loss": avg_val_loss, **val_metrics})

            # --- Epoch summary ---
            train_metrics = task.compute_metrics("train")
            epoch_logs = {
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in (task.compute_metrics("val").items() if val_loader else {})},
            }

            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(avg_val_loss)
            for k, v in train_metrics.items():
                self.history.setdefault(f"train_{k}", []).append(v)
            if val_loader:
                for k, v in task.compute_metrics("val").items():
                    self.history.setdefault(f"val_{k}", []).append(v)

            if self.verbose:
                msg = (f"Epoch [{epoch + 1}/{self.max_epochs}] "
                       f"| Train Loss: {avg_train_loss:.4f}")
                for k, v in train_metrics.items():
                    msg += f" {k}: {v:.4f}"
                if val_loader:
                    msg += f" | Val Loss: {avg_val_loss:.4f}"
                    for k, v in task.compute_metrics("val").items():
                        msg += f" {k}: {v:.4f}"
                print(msg)

            self._fire("on_epoch_end", task, epoch, epoch_logs)

            # Check early stopping
            if self._should_stop():
                break

        self._fire("on_train_end", task)
        self._current_train_loader = None

    def test(self, task: GenericTask, test_loader: DataLoader) -> dict:
        """
        Run evaluation on a test set.

        Returns:
            dict with test_loss and computed metrics.
        """
        task.reset_metrics("test")
        total_loss = 0.0
        num_batches = 0

        for batch in test_loader:
            step_logs = task.test_step(batch)
            total_loss += step_logs["loss"]
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        metrics = task.compute_metrics("test")
        results = {"test_loss": avg_loss, **metrics}

        if self.verbose:
            msg = f"Test Loss: {avg_loss:.4f}"
            for k, v in metrics.items():
                msg += f" | {k}: {v:.4f}"
            print(msg)

        return results

    def _fire(self, event: str, task: GenericTask, *args, **kwargs):
        """Dispatch an event to all registered callbacks."""
        for cb in self.callbacks:
            getattr(cb, event)(self, task, *args, **kwargs)

    def _should_stop(self) -> bool:
        """Check if any callback requests stopping."""
        for cb in self.callbacks:
            if isinstance(cb, EarlyStopping) and cb.should_stop:
                return True
        return False
