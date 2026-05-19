"""
Paper 09: GPipe - Efficient Training with Pipeline Parallelism
Version B: From-Scratch PyTorch Implementation

Implements GPipe's core mechanisms from first principles:
    1. PipelineStage: wraps a model chunk with input/output tracking
    2. MicroBatchScheduler: splits inputs and schedules through pipeline stages
    3. GradientAccumulator: accumulates gradients across micro-batches
    4. GPipeFromScratch: full pipeline with explicit clock-cycle scheduling

The key innovation of GPipe is that by splitting mini-batches into micro-batches,
pipeline bubbles are reduced from O(K-1) to O((K-1)/M) of total time,
where K = number of stages and M = number of micro-batches.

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
# Section 1: Pipeline Stage
# ============================================================================

class PipelineStage(nn.Module):
    """
    A single pipeline stage wrapping a model chunk.

    Each stage processes one micro-batch at a time and can track
    intermediate activations for the backward pass.

    Args:
        module: nn.Module representing this stage's computation.
        stage_id: Integer identifier for this stage.

    Input shape: (micro_batch_size, feature_dim)
    Output shape: (micro_batch_size, feature_dim) -- transformed by module
    """

    def __init__(self, module: nn.Module, stage_id: int):
        super().__init__()
        self.module = module
        self.stage_id = stage_id
        # Store activations for gradient computation
        self._input_cache = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process one micro-batch through this stage.

        Args:
            x: (micro_batch_size, ...) input tensor.

        Returns:
            Transformed tensor after passing through this stage's layers.
        """
        return self.module(x)

    def clear_cache(self):
        """Clear stored activations after backward pass."""
        self._input_cache = []


# ============================================================================
# Section 2: Micro-Batch Scheduler
# ============================================================================

class MicroBatchScheduler:
    """
    Splits a mini-batch into micro-batches and schedules their execution
    through pipeline stages.

    The scheduler implements GPipe's "fill-drain" pattern:
        - Fill phase: micro-batches enter the pipeline one at a time
        - Steady state: all stages are active on different micro-batches
        - Drain phase: last micro-batches exit the pipeline

    In a clock-cycle view with K stages and M micro-batches:
        - Stage k processes micro-batch m at clock cycle (k + m)
        - Total clock cycles: K + M - 1
        - Pipeline bubble ratio: (K - 1) / (K + M - 1)

    Args:
        num_micro_batches: Number of micro-batches M to split each batch into.
    """

    def __init__(self, num_micro_batches: int = 4):
        self.num_micro_batches = num_micro_batches

    def split(self, batch: torch.Tensor) -> list:
        """
        Split a batch into micro-batches.

        Args:
            batch: (batch_size, ...) input tensor.

        Returns:
            List of M tensors, each (micro_batch_size, ...).
        """
        return list(batch.chunk(self.num_micro_batches, dim=0))

    def schedule_forward(self, micro_batches: list,
                         stages: list) -> list:
        """
        Schedule micro-batches through pipeline stages (forward pass).

        Simulates the clock-cycle execution pattern:
            Clock 0: Stage 0 processes micro-batch 0
            Clock 1: Stage 0 processes micro-batch 1, Stage 1 processes micro-batch 0
            ...

        On a single device, this is sequential but demonstrates the scheduling.

        Args:
            micro_batches: List of M input micro-batch tensors.
            stages: List of K PipelineStage modules.

        Returns:
            List of M output tensors (one per micro-batch).
        """
        num_stages = len(stages)
        num_micros = len(micro_batches)

        # Track intermediate results: intermediates[m][k] = output of stage k for micro-batch m
        intermediates = [[None] * (num_stages + 1) for _ in range(num_micros)]

        # Set initial inputs
        for m in range(num_micros):
            intermediates[m][0] = micro_batches[m]

        # Simulate clock cycles
        total_clocks = num_stages + num_micros - 1
        for clock in range(total_clocks):
            # At each clock cycle, each stage processes the appropriate micro-batch
            for k in range(num_stages):
                m = clock - k  # Which micro-batch is at stage k
                if 0 <= m < num_micros:
                    # Stage k processes micro-batch m
                    stage_input = intermediates[m][k]
                    if stage_input is not None:
                        intermediates[m][k + 1] = stages[k](stage_input)

        # Collect final outputs
        outputs = [intermediates[m][num_stages] for m in range(num_micros)]
        return outputs


# ============================================================================
# Section 3: Gradient Accumulator
# ============================================================================

class GradientAccumulator:
    """
    Accumulates gradients across multiple micro-batches before applying
    an optimizer step.

    In GPipe, each micro-batch computes its own loss and gradients.
    Gradients are accumulated (summed) and the optimizer steps once
    per full mini-batch. This is mathematically equivalent to processing
    the full mini-batch at once (up to numerical precision).

    Args:
        model: The model whose gradients to accumulate.
        optimizer: The optimizer to step after accumulation.
        num_accumulation_steps: Number of micro-batches to accumulate over.
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 num_accumulation_steps: int):
        self.model = model
        self.optimizer = optimizer
        self.num_accumulation_steps = num_accumulation_steps
        self._step_count = 0

    def zero_grad(self):
        """Zero gradients at the start of a new mini-batch."""
        self.optimizer.zero_grad()
        self._step_count = 0

    def accumulate(self, loss: torch.Tensor):
        """
        Backward pass with gradient accumulation.

        Scales loss by 1/M to match the mean across micro-batches.

        Args:
            loss: Scalar loss for one micro-batch.
        """
        scaled_loss = loss / self.num_accumulation_steps
        scaled_loss.backward()
        self._step_count += 1

    def step(self):
        """Apply accumulated gradients via optimizer step."""
        self.optimizer.step()

    @property
    def should_step(self) -> bool:
        """Whether we have accumulated enough micro-batches to step."""
        return self._step_count >= self.num_accumulation_steps


# ============================================================================
# Section 4: Full GPipe From Scratch
# ============================================================================

class GPipeFromScratch(nn.Module):
    """
    Complete GPipe implementation from scratch.

    Combines:
        - Model partitioning into PipelineStages
        - MicroBatchScheduler for forward pass scheduling
        - Proper gradient flow through the pipeline

    Args:
        layers: List of nn.Module layers to form the full model.
        num_stages: Number of pipeline stages K.
        num_micro_batches: Number of micro-batches M.

    Input shape: (batch_size, input_dim)
    Output shape: (batch_size, output_dim)
    """

    def __init__(self, layers: list, num_stages: int = 4,
                 num_micro_batches: int = 4):
        super().__init__()
        self.num_micro_batches = num_micro_batches
        self.scheduler = MicroBatchScheduler(num_micro_batches)

        # Partition layers into stages
        n = len(layers)
        stage_sizes = [n // num_stages] * num_stages
        for i in range(n % num_stages):
            stage_sizes[i] += 1

        self.stages = nn.ModuleList()
        idx = 0
        for stage_id, size in enumerate(stage_sizes):
            stage_module = nn.Sequential(*layers[idx:idx + size])
            self.stages.append(PipelineStage(stage_module, stage_id))
            idx += size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with micro-batch pipeline scheduling.

        Args:
            x: (batch_size, input_dim) input features.

        Returns:
            (batch_size, output_dim) model output after all stages.
        """
        # Split into micro-batches
        micro_batches = self.scheduler.split(x)

        # Schedule through pipeline
        outputs = self.scheduler.schedule_forward(micro_batches, self.stages)

        # Concatenate outputs in order
        return torch.cat(outputs, dim=0)

    def get_pipeline_stats(self) -> dict:
        """
        Compute pipeline efficiency statistics.

        Returns:
            Dict with bubble ratio, utilization, etc.
        """
        K = len(self.stages)
        M = self.num_micro_batches
        total_clocks = K + M - 1
        useful_clocks = K * M  # Total stage-clock slots used
        total_slots = K * total_clocks  # Total available stage-clock slots
        bubble_slots = total_slots - useful_clocks
        bubble_ratio = bubble_slots / total_slots

        return {
            "num_stages": K,
            "num_micro_batches": M,
            "total_clock_cycles": total_clocks,
            "bubble_ratio": bubble_ratio,
            "utilization": 1.0 - bubble_ratio,
        }


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify that GPipeFromScratch produces correct outputs.

    Tests:
        1. Output shape is correct for various batch sizes
        2. Output matches a simple sequential forward pass (no pipelining)
        3. Model can overfit a tiny batch (gradient flow through pipeline works)
        4. Pipeline statistics are computed correctly
    """
    print("=" * 60)
    print("Verification: GPipeFromScratch")
    print("=" * 60)

    torch.manual_seed(42)

    input_dim = 16
    hidden_dim = 32
    num_classes = 4
    num_stages = 4
    num_micro_batches = 4

    # Build layers
    layers = [
        nn.Linear(input_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, num_classes),
    ]

    # Create pipeline model
    pipeline = GPipeFromScratch(layers, num_stages=num_stages,
                                num_micro_batches=num_micro_batches)

    # Test 1: Output shape
    batch_size = 16
    x = torch.randn(batch_size, input_dim)
    output = pipeline(x)
    assert output.shape == (batch_size, num_classes), \
        f"Expected {(batch_size, num_classes)}, got {output.shape}"
    print(f"[PASS] Output shape: {output.shape}")

    # Test 2: Equivalence with sequential forward pass
    # Build the same model as a flat sequential
    flat_layers = []
    for stage in pipeline.stages:
        for layer in stage.module:
            flat_layers.append(layer)
    flat_model = nn.Sequential(*flat_layers)

    x_test = torch.randn(8, input_dim)
    pipeline.eval()
    flat_model.eval()

    out_pipeline = pipeline(x_test)
    out_flat = flat_model(x_test)
    diff = (out_pipeline - out_flat).abs().max().item()
    assert diff < 1e-5, f"Pipeline vs flat mismatch: {diff}"
    print(f"[PASS] Pipeline matches flat model: max diff = {diff:.2e}")

    # Test 3: Can overfit a tiny batch
    pipeline.train()
    optimizer = torch.optim.Adam(pipeline.parameters(), lr=1e-3)
    accumulator = GradientAccumulator(pipeline, optimizer, num_micro_batches)

    x_tiny = torch.randn(8, input_dim)
    y_tiny = torch.randint(0, num_classes, (8,))

    initial_loss = None
    for step in range(150):
        accumulator.zero_grad()

        # Process full batch through pipeline
        logits = pipeline(x_tiny)
        loss = F.cross_entropy(logits, y_tiny)

        if initial_loss is None:
            initial_loss = loss.item()

        # Accumulate gradient for full batch
        loss.backward()
        accumulator.optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.3, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 4: Pipeline statistics
    stats = pipeline.get_pipeline_stats()
    K, M = num_stages, num_micro_batches
    expected_bubble = (K * (K + M - 1) - K * M) / (K * (K + M - 1))
    assert abs(stats["bubble_ratio"] - expected_bubble) < 1e-6
    print(f"[PASS] Pipeline stats: utilization={stats['utilization']:.2%}, "
          f"bubble={stats['bubble_ratio']:.2%}")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 6: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    # Run verification
    verify_equivalence()
    print()

    # Training demo
    print("=" * 60)
    print("GPipe From Scratch - Training Demo")
    print("=" * 60)

    # Configuration
    input_dim = 32
    hidden_dim = 64
    num_classes = 5
    num_stages = 4
    num_micro_batches = 4
    batch_size = 64
    num_samples = 800

    # Synthetic data
    torch.manual_seed(42)
    X = torch.randn(num_samples, input_dim)
    y = torch.randint(0, num_classes, (num_samples,))

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                              drop_last=True)

    # Build deep model layers
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    for _ in range(10):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
    layers.append(nn.Linear(hidden_dim, num_classes))

    # Create pipeline
    pipeline = GPipeFromScratch(layers, num_stages=num_stages,
                                num_micro_batches=num_micro_batches)

    stats = pipeline.get_pipeline_stats()
    print(f"\nPipeline Configuration:")
    print(f"  Stages: {stats['num_stages']}")
    print(f"  Micro-batches: {stats['num_micro_batches']}")
    print(f"  Clock cycles per batch: {stats['total_clock_cycles']}")
    print(f"  Utilization: {stats['utilization']:.2%}")
    print(f"  Parameters: {sum(p.numel() for p in pipeline.parameters()):,}")

    # Training with gradient accumulation
    optimizer = torch.optim.Adam(pipeline.parameters(), lr=1e-3)
    accumulator = GradientAccumulator(pipeline, optimizer, num_micro_batches)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nTraining:")
    for epoch in range(15):
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            accumulator.zero_grad()

            logits = pipeline(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            accumulator.optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = correct / total
        print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | Acc: {acc:.4f}")

    print("\nDemo complete!")
