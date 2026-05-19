"""
Core training framework for PyTorch implementations.

Provides a reusable trainer, task wrapper, metrics, callbacks, and utilities
that can be applied to any model architecture.

Usage:
    from core import GenericTask, MyTrainer, AccuracyMetric, EarlyStopping, set_seed

    set_seed(42)
    task = GenericTask(model, loss_fn=nn.CrossEntropyLoss(), metrics=[AccuracyMetric()])
    trainer = MyTrainer(max_epochs=50, callbacks=[EarlyStopping(patience=5)])
    trainer.fit(task, train_loader, val_loader)
"""
from .device import get_device, to_device
from .metrics import BaseMetric, AccuracyMetric, PerplexityMetric, MSEMetric
from .callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    LRSchedulerCallback,
    GradientClipCallback,
    ProgressBarCallback,
)
from .task import GenericTask
from .trainer import MyTrainer
from .utils import set_seed, model_summary, count_parameters

__all__ = [
    "get_device",
    "to_device",
    "BaseMetric",
    "AccuracyMetric",
    "PerplexityMetric",
    "MSEMetric",
    "Callback",
    "EarlyStopping",
    "ModelCheckpoint",
    "LRSchedulerCallback",
    "GradientClipCallback",
    "ProgressBarCallback",
    "GenericTask",
    "MyTrainer",
    "set_seed",
    "model_summary",
    "count_parameters",
]
