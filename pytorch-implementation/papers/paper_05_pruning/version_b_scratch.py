"""
Paper 05: Neural Network Pruning via the Minimum Description Length Principle
Version B: From-Scratch Implementation with Manual Masks

Architecture:
    - PrunableLinear: nn.Linear + binary mask tensor, forward = (weight * mask) @ input
    - PrunableClassifier: Stacks PrunableLinear layers with ReLU activations
    - IterativePruner: Prunes smallest-magnitude weights, updates masks, fine-tunes

Shapes (input_dim=20, hidden=64, classes=4):
    Input:  (batch_size, 20)
    Hidden: (batch_size, 64) -> (batch_size, 64)
    Output: (batch_size, 4)

Key Insight:
    MDL principle: the best model minimizes total description length =
    model_complexity (non-zero weights) + data_misfit (training error).
    Pruning reduces model complexity; if accuracy is maintained, we have
    a better model by MDL.

Task:
    Synthetic classification, demonstrating accuracy recovery after pruning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from core import set_seed, get_device


# ============================================================================
# Section 1: PrunableLinear - Linear layer with explicit binary mask
# ============================================================================

class PrunableLinear(nn.Module):
    """
    A linear layer with an explicit binary mask for weight pruning.

    The forward pass computes: output = input @ (weight * mask).T + bias
    Pruned weights remain in memory but are zeroed out by the mask.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: If True, adds a learnable bias.

    Attributes:
        mask: Binary buffer (not a parameter) of shape (out_features, in_features).
              1 = active weight, 0 = pruned weight.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        # Binary mask: 1 = keep, 0 = pruned
        self.register_buffer('mask', torch.ones(out_features, in_features))

        # Initialize weights (Kaiming uniform)
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = in_features
            bound = 1 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with masked weights.

        Args:
            x: (batch_size, in_features)
        Returns:
            output: (batch_size, out_features)
        """
        # Apply mask to weights - pruned weights contribute nothing
        masked_weight = self.weight * self.mask
        return F.linear(x, masked_weight, self.bias)

    def get_sparsity(self) -> float:
        """Return fraction of pruned (zeroed) weights in this layer."""
        total = self.mask.numel()
        pruned = (self.mask == 0).sum().item()
        return pruned / total

    def prune_by_magnitude(self, fraction: float):
        """
        Prune the smallest-magnitude weights by setting their mask to 0.

        Args:
            fraction: Fraction of currently-active weights to prune (0.0 to 1.0).
        """
        with torch.no_grad():
            # Only consider currently active weights
            active_mask = self.mask.bool()
            active_weights = self.weight[active_mask].abs()

            if active_weights.numel() == 0:
                return

            # Find threshold: prune the bottom `fraction` of active weights
            n_to_prune = int(fraction * active_weights.numel())
            if n_to_prune == 0:
                return

            threshold = active_weights.kthvalue(n_to_prune).values.item()

            # Update mask: zero out weights below threshold (among active ones)
            new_mask = self.mask.clone()
            prune_condition = (self.weight.abs() <= threshold) & active_mask
            new_mask[prune_condition] = 0.0
            self.mask.copy_(new_mask)

            # Also zero the actual weights (so gradients don't accumulate there)
            self.weight.data[self.mask == 0] = 0.0


# ============================================================================
# Section 2: PrunableClassifier - Multi-layer network with PrunableLinear
# ============================================================================

class PrunableClassifier(nn.Module):
    """
    A feedforward classifier using PrunableLinear layers.

    Architecture: input -> PrunableLinear(H) -> ReLU -> PrunableLinear(H) -> ReLU -> PrunableLinear(C)

    Args:
        input_dim: Number of input features.
        hidden_dim: Hidden layer size.
        num_classes: Number of output classes.
    """

    def __init__(self, input_dim: int = 20, hidden_dim: int = 64, num_classes: int = 4):
        super().__init__()
        self.fc1 = PrunableLinear(input_dim, hidden_dim)
        self.fc2 = PrunableLinear(hidden_dim, hidden_dim)
        self.fc3 = PrunableLinear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through masked layers.

        Args:
            x: (batch_size, input_dim)
        Returns:
            logits: (batch_size, num_classes)
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def get_prunable_layers(self) -> list:
        """Return all PrunableLinear layers."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def get_total_sparsity(self) -> float:
        """Compute overall sparsity across all prunable layers."""
        total = 0
        pruned = 0
        for layer in self.get_prunable_layers():
            total += layer.mask.numel()
            pruned += (layer.mask == 0).sum().item()
        return pruned / total if total > 0 else 0.0


# ============================================================================
# Section 3: IterativePruner - Prune smallest weights, fine-tune, repeat
# ============================================================================

class IterativePruner:
    """
    Iterative magnitude-based pruning with fine-tuning.

    Strategy:
    1. Start with a trained model
    2. Prune a fraction of remaining weights (smallest magnitude)
    3. Fine-tune to recover accuracy
    4. Repeat until target sparsity is reached

    This implements the MDL principle: we seek the simplest model
    (fewest non-zero parameters) that still explains the data well.

    Args:
        prune_fraction_per_step: Fraction of active weights to prune each iteration.
        finetune_epochs: Number of fine-tuning epochs after each pruning step.
        finetune_lr: Learning rate for fine-tuning.
    """

    def __init__(
        self,
        prune_fraction_per_step: float = 0.2,
        finetune_epochs: int = 10,
        finetune_lr: float = 5e-4,
    ):
        self.prune_fraction_per_step = prune_fraction_per_step
        self.finetune_epochs = finetune_epochs
        self.finetune_lr = finetune_lr

    def prune_step(self, model: PrunableClassifier):
        """Apply one round of magnitude pruning to all prunable layers."""
        for layer in model.get_prunable_layers():
            layer.prune_by_magnitude(self.prune_fraction_per_step)

    def finetune(self, model, train_loader, criterion, device):
        """Fine-tune the model after pruning to recover accuracy."""
        model.train()
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.finetune_lr,
        )
        for _ in range(self.finetune_epochs):
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()

                # Zero gradients for pruned weights (they stay dead)
                with torch.no_grad():
                    for layer in model.get_prunable_layers():
                        if layer.weight.grad is not None:
                            layer.weight.grad *= layer.mask

                optimizer.step()

                # Enforce mask after optimizer step
                with torch.no_grad():
                    for layer in model.get_prunable_layers():
                        layer.weight.data *= layer.mask

    def iterative_prune(
        self,
        model: PrunableClassifier,
        train_loader: DataLoader,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        n_steps: int = 5,
    ) -> list:
        """
        Run multiple rounds of prune -> fine-tune.

        Returns:
            List of dicts with sparsity and accuracy at each step.
        """
        results = []

        # Record initial state
        acc = self._evaluate(model, test_loader, device)
        sparsity = model.get_total_sparsity()
        results.append({"step": 0, "sparsity": sparsity, "accuracy": acc})
        print(f"  Step 0 (initial) | Sparsity: {sparsity:.4f} | Accuracy: {acc:.4f}")

        for step in range(1, n_steps + 1):
            # Prune
            self.prune_step(model)
            acc_before_ft = self._evaluate(model, test_loader, device)

            # Fine-tune
            self.finetune(model, train_loader, criterion, device)
            acc_after_ft = self._evaluate(model, test_loader, device)
            sparsity = model.get_total_sparsity()

            results.append({
                "step": step,
                "sparsity": sparsity,
                "accuracy": acc_after_ft,
                "acc_before_finetune": acc_before_ft,
            })
            print(
                f"  Step {step} | Sparsity: {sparsity:.4f} | "
                f"Acc (pre-FT): {acc_before_ft:.4f} | Acc (post-FT): {acc_after_ft:.4f}"
            )

        return results

    def _evaluate(self, model, loader, device):
        """Compute classification accuracy."""
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch).argmax(dim=-1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        return correct / total if total > 0 else 0.0


# ============================================================================
# Section 4: Data Generation
# ============================================================================

def generate_classification_data(n_samples=2000, input_dim=20, num_classes=4, seed=42):
    """
    Generate synthetic classification data with cluster structure.

    Each class has a distinct centroid in input space, with Gaussian noise.

    Returns:
        X: (n_samples, input_dim)
        y: (n_samples,) integer labels
    """
    set_seed(seed)
    X = torch.randn(n_samples, input_dim)
    centers = torch.randn(num_classes, input_dim) * 2.0
    y = torch.randint(0, num_classes, (n_samples,))
    for c in range(num_classes):
        mask = (y == c)
        X[mask] += centers[c]
    return X, y


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify the from-scratch implementation:
    1. Check that PrunableLinear produces correct output shapes
    2. Check that masking actually zeros weights
    3. Check that the model can overfit a small batch
    4. Check sparsity computation is correct
    """
    print("=" * 60)
    print("VERIFICATION: PrunableLinear and IterativePruner")
    print("=" * 60)

    set_seed(42)
    device = get_device()

    # Test 1: Shape verification
    print("\n[Test 1] Shape verification...")
    layer = PrunableLinear(20, 64).to(device)
    x = torch.randn(8, 20, device=device)
    out = layer(x)
    assert out.shape == (8, 64), f"Expected (8, 64), got {out.shape}"
    print(f"  PrunableLinear(20, 64): input (8, 20) -> output {tuple(out.shape)}  PASS")

    model = PrunableClassifier(input_dim=20, hidden_dim=64, num_classes=4).to(device)
    logits = model(x)
    assert logits.shape == (8, 4), f"Expected (8, 4), got {logits.shape}"
    print(f"  PrunableClassifier: input (8, 20) -> output {tuple(logits.shape)}  PASS")

    # Test 2: Mask functionality
    print("\n[Test 2] Mask functionality...")
    layer = PrunableLinear(10, 10).to(device)
    layer.mask.zero_()  # Prune everything
    x = torch.randn(4, 10, device=device)
    out = layer(x)
    # Output should just be bias (weights are all masked)
    expected = layer.bias.unsqueeze(0).expand(4, -1)
    diff = (out - expected).abs().max().item()
    assert diff < 1e-5, f"Masked output should equal bias, diff={diff}"
    print(f"  Fully masked layer outputs only bias. Max diff: {diff:.2e}  PASS")

    # Test 3: Sparsity computation
    print("\n[Test 3] Sparsity computation...")
    layer = PrunableLinear(100, 100).to(device)
    assert layer.get_sparsity() == 0.0, "Initial sparsity should be 0"
    layer.prune_by_magnitude(0.5)
    sparsity = layer.get_sparsity()
    assert 0.45 < sparsity < 0.55, f"Expected ~0.5 sparsity, got {sparsity}"
    print(f"  After pruning 50%: sparsity = {sparsity:.4f}  PASS")

    # Test 4: Overfit a small batch
    print("\n[Test 4] Overfit small batch...")
    model = PrunableClassifier(input_dim=10, hidden_dim=32, num_classes=3).to(device)
    X_small = torch.randn(16, 10, device=device)
    y_small = torch.randint(0, 3, (16,), device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for i in range(200):
        optimizer.zero_grad()
        loss = criterion(model(X_small), y_small)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_small).argmax(dim=-1)
        acc = (preds == y_small).float().mean().item()

    assert acc > 0.9, f"Expected >90% overfit accuracy, got {acc:.4f}"
    print(f"  Overfit accuracy: {acc:.4f} (expected >0.9)  PASS")

    # Test 5: Pruning preserves ability to fine-tune
    print("\n[Test 5] Prune then fine-tune recovers accuracy...")
    # Prune 50% of weights
    for layer in model.get_prunable_layers():
        layer.prune_by_magnitude(0.5)

    # Check accuracy dropped
    with torch.no_grad():
        preds_pruned = model(X_small).argmax(dim=-1)
        acc_pruned = (preds_pruned == y_small).float().mean().item()
    print(f"  Accuracy after pruning (before FT): {acc_pruned:.4f}")

    # Fine-tune
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for i in range(200):
        optimizer.zero_grad()
        loss = criterion(model(X_small), y_small)
        loss.backward()
        with torch.no_grad():
            for layer in model.get_prunable_layers():
                if layer.weight.grad is not None:
                    layer.weight.grad *= layer.mask
        optimizer.step()
        with torch.no_grad():
            for layer in model.get_prunable_layers():
                layer.weight.data *= layer.mask

    model.eval()
    with torch.no_grad():
        preds_ft = model(X_small).argmax(dim=-1)
        acc_ft = (preds_ft == y_small).float().mean().item()
    assert acc_ft > 0.8, f"Expected >80% after fine-tuning, got {acc_ft:.4f}"
    print(f"  Accuracy after fine-tuning: {acc_ft:.4f}  PASS")

    print("\n" + "=" * 60)
    print("ALL VERIFICATION TESTS PASSED")
    print("=" * 60)


# ============================================================================
# Section 6: Main Demo
# ============================================================================

def main():
    """
    Full demo: train, iteratively prune, show accuracy vs sparsity.
    Demonstrates the MDL principle: prune to find minimal description
    of the data that still achieves good accuracy.
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    # Generate data
    X, y = generate_classification_data(n_samples=2000, input_dim=20, num_classes=4)
    X_train, y_train = X[:1600], y[:1600]
    X_test, y_test = X[1600:], y[1600:]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64, shuffle=False)

    # Build and train dense model
    model = PrunableClassifier(input_dim=20, hidden_dim=64, num_classes=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Phase 1: Training dense model ---")
    model.train()
    for epoch in range(30):
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                correct = sum(
                    (model(xb.to(device)).argmax(-1) == yb.to(device)).sum().item()
                    for xb, yb in test_loader
                )
                acc = correct / len(X_test)
            print(f"  Epoch {epoch+1:3d} | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.4f}")
            model.train()

    # Iterative pruning
    print("\n--- Phase 2: Iterative Pruning (from scratch) ---")
    pruner = IterativePruner(
        prune_fraction_per_step=0.3,
        finetune_epochs=15,
        finetune_lr=5e-4,
    )
    results = pruner.iterative_prune(
        model, train_loader, test_loader, criterion, device, n_steps=6
    )

    print("\n--- Summary ---")
    print(f"{'Step':<6} {'Sparsity':<12} {'Accuracy':<12}")
    print("-" * 30)
    for r in results:
        print(f"{r['step']:<6} {r['sparsity']:<12.4f} {r['accuracy']:<12.4f}")

    print("\nMDL interpretation: pruning reduces model complexity.")
    print("Accuracy is maintained until too many weights are removed.")


if __name__ == "__main__":
    verify_equivalence()
    print("\n\n")
    main()
