"""
Paper 09: GPipe - Efficient Training with Pipeline Parallelism
Version A: High-Level PyTorch Implementation

Simulates pipeline parallelism using micro-batching on a single device (CPU).
The key idea of GPipe is to split a model into sequential stages and split
each mini-batch into smaller micro-batches that flow through the pipeline,
improving device utilization and enabling training of very large models.

Architecture:
    - A deep model is partitioned into K sequential stages (nn.Sequential chunks)
    - Each mini-batch is split into M micro-batches
    - Micro-batches flow through stages in a pipelined fashion
    - Gradients are accumulated across micro-batches before optimizer step

This simulation demonstrates the concept without actual multi-GPU placement.

Input: (batch_size, input_dim) feature vectors
Output: (batch_size, num_classes) logits
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================================
# Section 1: Model Partitioning Utility
# ============================================================================

def partition_model(model: nn.Sequential, num_stages: int) -> list:
    """
    Partition a Sequential model into roughly equal stages.

    Args:
        model: nn.Sequential with N layers.
        num_stages: Number of pipeline stages K.

    Returns:
        List of K nn.Sequential modules, each containing a subset of layers.
    """
    layers = list(model.children())
    n = len(layers)
    # Divide layers as evenly as possible among stages
    stage_sizes = [n // num_stages] * num_stages
    for i in range(n % num_stages):
        stage_sizes[i] += 1

    stages = []
    idx = 0
    for size in stage_sizes:
        stage = nn.Sequential(*layers[idx:idx + size])
        stages.append(stage)
        idx += size

    return stages


# ============================================================================
# Section 2: GPipe-Style Pipeline (CPU Simulation)
# ============================================================================

class GPipePipeline(nn.Module):
    """
    GPipe-style pipeline parallelism simulator.

    Splits a model into stages and processes micro-batches through them
    in a pipelined fashion. On a single device this doesn't provide speedup,
    but it demonstrates the micro-batch scheduling and gradient accumulation
    that enables GPipe's memory efficiency.

    Args:
        model: nn.Sequential model to partition.
        num_stages: Number of pipeline stages.
        num_micro_batches: Number of micro-batches to split each batch into.

    Input shape: (batch_size, input_dim)
    Output shape: (batch_size, output_dim)
    """

    def __init__(self, model: nn.Sequential, num_stages: int = 4,
                 num_micro_batches: int = 4):
        super().__init__()
        self.num_micro_batches = num_micro_batches
        self.stages = nn.ModuleList(
            [nn.Sequential(*s) for s in [partition_model(model, num_stages)][0]]
            if False else partition_model(model, num_stages)
        )
        # Re-wrap as ModuleList for proper parameter registration
        self.stages = nn.ModuleList(self.stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with micro-batch pipelining.

        Steps:
            1. Split input into M micro-batches
            2. Process each micro-batch through all stages sequentially
            3. Concatenate outputs

        In a real multi-GPU setting, stages would run on different devices
        and micro-batches would overlap, filling the pipeline bubble.

        Args:
            x: (batch_size, input_dim) input tensor.

        Returns:
            (batch_size, output_dim) concatenated micro-batch outputs.
        """
        # Split into micro-batches along batch dimension
        micro_batches = x.chunk(self.num_micro_batches, dim=0)
        outputs = []

        for micro_batch in micro_batches:
            # Each micro-batch flows through all stages
            h = micro_batch
            for stage in self.stages:
                h = stage(h)
            outputs.append(h)

        # Concatenate all micro-batch outputs
        return torch.cat(outputs, dim=0)


# ============================================================================
# Section 3: Deep Classification Model
# ============================================================================

def build_deep_model(input_dim: int, hidden_dim: int, num_classes: int,
                     num_layers: int = 12) -> nn.Sequential:
    """
    Build a deep feedforward model suitable for pipeline partitioning.

    Architecture: Linear -> ReLU -> ... (repeated) -> Linear (output)

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension.
        num_classes: Number of output classes.
        num_layers: Total number of linear layers (including output).

    Returns:
        nn.Sequential model with num_layers layers.
    """
    layers = []

    # First layer: input_dim -> hidden_dim
    layers.append(nn.Linear(input_dim, hidden_dim))
    layers.append(nn.ReLU())

    # Hidden layers: hidden_dim -> hidden_dim
    for _ in range(num_layers - 2):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.ReLU())

    # Output layer: hidden_dim -> num_classes
    layers.append(nn.Linear(hidden_dim, num_classes))

    return nn.Sequential(*layers)


# ============================================================================
# Section 4: Training with Gradient Accumulation
# ============================================================================

def train_with_gpipe(pipeline: GPipePipeline, train_loader: DataLoader,
                     epochs: int = 10, lr: float = 1e-3):
    """
    Train a GPipe pipeline model with gradient accumulation across micro-batches.

    The key insight: even though micro-batches are processed sequentially,
    gradients accumulate across all micro-batches before the optimizer step,
    making it equivalent to training on the full mini-batch.

    Args:
        pipeline: GPipePipeline model.
        train_loader: DataLoader providing (input, target) batches.
        epochs: Number of training epochs.
        lr: Learning rate.
    """
    optimizer = torch.optim.Adam(pipeline.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            # Forward through pipeline (handles micro-batching internally)
            logits = pipeline(batch_x)
            loss = loss_fn(logits, batch_y)

            # Backward and update
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
              f"Accuracy: {accuracy:.4f}")


# ============================================================================
# Section 5: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("GPipe Pipeline Parallelism - High-Level Demo")
    print("=" * 60)

    # Configuration
    input_dim = 32
    hidden_dim = 64
    num_classes = 5
    num_layers = 12  # Deep model to partition
    num_stages = 4   # Pipeline stages
    num_micro_batches = 4
    batch_size = 64
    num_samples = 1000

    # Create synthetic classification data
    X = torch.randn(num_samples, input_dim)
    # Labels based on a simple rule (sum of features)
    y = (X.sum(dim=1) > 0).long()
    # Make it multi-class
    y = torch.randint(0, num_classes, (num_samples,))

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                              drop_last=True)

    # Build deep model and wrap in pipeline
    base_model = build_deep_model(input_dim, hidden_dim, num_classes, num_layers)
    pipeline = GPipePipeline(base_model, num_stages=num_stages,
                             num_micro_batches=num_micro_batches)

    # Print pipeline structure
    print(f"\nModel: {num_layers} layers split into {num_stages} stages")
    print(f"Micro-batches per mini-batch: {num_micro_batches}")
    print(f"Parameters: {sum(p.numel() for p in pipeline.parameters()):,}")
    print(f"\nPipeline stages:")
    for i, stage in enumerate(pipeline.stages):
        n_params = sum(p.numel() for p in stage.parameters())
        print(f"  Stage {i}: {n_params:,} parameters")
    print()

    # Train
    print("Training:")
    train_with_gpipe(pipeline, train_loader, epochs=15, lr=1e-3)

    # Verify forward pass shape
    sample = X[:8]
    output = pipeline(sample)
    print(f"\nForward pass: input {sample.shape} -> output {output.shape}")
    print("Demo complete!")
