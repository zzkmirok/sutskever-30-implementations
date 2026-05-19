"""
Paper 05: Neural Network Pruning via the Minimum Description Length Principle
Version A: High-Level PyTorch Implementation using torch.nn.utils.prune

Architecture:
    - Simple feedforward classifier: Linear(input) -> ReLU -> Linear -> ReLU -> Linear(classes)
    - Uses PyTorch's built-in pruning utilities (L1Unstructured, global_unstructured)
    - Demonstrates iterative pruning: prune -> fine-tune -> measure accuracy

Shapes (for a classification task with input_dim=20, hidden=64, classes=4):
    Input:  (batch_size, 20)
    Hidden: (batch_size, 64) -> (batch_size, 64)
    Output: (batch_size, 4)

Task:
    Synthetic classification on a linearly-separable dataset.
    Shows accuracy vs sparsity tradeoff as we prune more weights.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset

from core import set_seed, get_device


# ============================================================================
# Section 1: Simple Classifier Model
# ============================================================================

class SimpleClassifier(nn.Module):
    """
    A 3-layer feedforward network for classification.

    Architecture: input -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Linear(num_classes)

    Args:
        input_dim: Number of input features.
        hidden_dim: Number of hidden units per layer.
        num_classes: Number of output classes.
    """

    def __init__(self, input_dim: int = 20, hidden_dim: int = 64, num_classes: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (batch_size, input_dim)
        Returns:
            logits: (batch_size, num_classes)
        """
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================================
# Section 2: Pruning Utilities (using torch.nn.utils.prune)
# ============================================================================

def get_sparsity(model: nn.Module) -> float:
    """Calculate the fraction of zero-valued parameters in the model."""
    total = 0
    zeros = 0
    for param in model.parameters():
        total += param.numel()
        zeros += (param == 0).sum().item()
    return zeros / total if total > 0 else 0.0


def apply_global_pruning(model: nn.Module, amount: float):
    """
    Apply global L1 unstructured pruning across all Linear layers.

    Args:
        model: The neural network to prune.
        amount: Fraction of weights to prune (0.0 to 1.0).
    """
    parameters_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            parameters_to_prune.append((module, 'weight'))

    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )


def make_pruning_permanent(model: nn.Module):
    """Remove pruning reparameterization, making masks permanent."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            try:
                prune.remove(module, 'weight')
            except ValueError:
                pass  # No pruning applied to this layer


# ============================================================================
# Section 3: Data Generation
# ============================================================================

def generate_classification_data(
    n_samples: int = 2000,
    input_dim: int = 20,
    num_classes: int = 4,
    seed: int = 42,
):
    """
    Generate synthetic classification data with clear cluster structure.

    Returns:
        X: (n_samples, input_dim)
        y: (n_samples,) integer labels in [0, num_classes)
    """
    set_seed(seed)
    X = torch.randn(n_samples, input_dim)
    # Create class-dependent signal in first few dimensions
    centers = torch.randn(num_classes, input_dim) * 2.0
    y = torch.randint(0, num_classes, (n_samples,))
    for c in range(num_classes):
        mask = (y == c)
        X[mask] += centers[c]
    return X, y


# ============================================================================
# Section 4: Training and Evaluation
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            preds = logits.argmax(dim=-1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
    return correct / total if total > 0 else 0.0


# ============================================================================
# Section 5: Main Demo - Iterative Pruning with Accuracy Tracking
# ============================================================================

def main():
    """
    Demonstrate iterative pruning:
    1. Train a full model to convergence
    2. Iteratively prune increasing fractions of weights
    3. Fine-tune after each pruning step
    4. Report accuracy vs sparsity tradeoff
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    # Generate data
    X, y = generate_classification_data(n_samples=2000, input_dim=20, num_classes=4)
    X_train, y_train = X[:1600], y[:1600]
    X_test, y_test = X[1600:], y[1600:]

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=64, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(X_test, y_test), batch_size=64, shuffle=False
    )

    # Build and train model
    model = SimpleClassifier(input_dim=20, hidden_dim=64, num_classes=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Phase 1: Training full (dense) model ---")
    for epoch in range(30):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        if (epoch + 1) % 10 == 0:
            acc = evaluate(model, test_loader, device)
            print(f"  Epoch {epoch+1:3d} | Loss: {loss:.4f} | Test Acc: {acc:.4f}")

    baseline_acc = evaluate(model, test_loader, device)
    print(f"\nBaseline (dense) accuracy: {baseline_acc:.4f}")
    print(f"Baseline sparsity: {get_sparsity(model):.4f}")

    # Iterative pruning
    print("\n--- Phase 2: Iterative Pruning ---")
    print(f"{'Prune %':<10} {'Sparsity':<12} {'Acc (before FT)':<18} {'Acc (after FT)':<18}")
    print("-" * 58)

    prune_fractions = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95]

    for target_fraction in prune_fractions:
        # Reset model to baseline and apply pruning at target level
        model_pruned = SimpleClassifier(input_dim=20, hidden_dim=64, num_classes=4).to(device)
        model_pruned.load_state_dict(model.state_dict())

        apply_global_pruning(model_pruned, amount=target_fraction)
        acc_before = evaluate(model_pruned, test_loader, device)

        # Fine-tune after pruning
        optimizer_ft = torch.optim.Adam(model_pruned.parameters(), lr=5e-4)
        for _ in range(15):
            train_epoch(model_pruned, train_loader, optimizer_ft, criterion, device)

        acc_after = evaluate(model_pruned, test_loader, device)
        sparsity = get_sparsity(model_pruned)

        print(f"{target_fraction*100:>5.0f}%     {sparsity:<12.4f} {acc_before:<18.4f} {acc_after:<18.4f}")

        make_pruning_permanent(model_pruned)

    print("\n--- Summary ---")
    print("MDL pruning principle: simpler models (more pruning) may generalize")
    print("better up to a point, then accuracy degrades as capacity is lost.")


if __name__ == "__main__":
    main()
