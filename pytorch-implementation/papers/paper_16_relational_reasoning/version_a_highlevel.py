"""
Paper 16: Relational Reasoning (Relation Networks)
Version A: High-Level PyTorch Implementation

Implements the Relation Network from "A simple neural network module for
relational reasoning" (Santoro et al., 2017).

Key idea: reason about relationships between all pairs of objects.
    - Extract all O(n^2) object pairs from a set of n objects
    - g_theta processes each pair to produce a "relation" representation
    - Sum all pair outputs (permutation invariant aggregation)
    - f_phi maps the aggregated relations to the final prediction

Architecture:
    objects: (batch, n_objects, object_dim)
    -> all_pairs: (batch, n_objects^2, 2*object_dim)
    -> g_theta(pair): (batch, n_objects^2, relation_dim)
    -> sum: (batch, relation_dim)
    -> f_phi: (batch, num_classes)

Input: (batch_size, num_objects, object_dim) set of object features
Output: (batch_size, num_classes) classification logits
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================================
# Section 1: Relation Network
# ============================================================================

class RelationNetwork(nn.Module):
    """
    Relation Network for relational reasoning.

    Processes all pairs of objects through g_theta, sums the results,
    and feeds through f_phi for the final prediction. This architecture
    can learn arbitrary relations between objects without explicit
    relational structure.

    Args:
        object_dim: Feature dimension of each object.
        relation_dim: Output dimension of g_theta (per-pair).
        hidden_dim: Hidden layer size in g_theta and f_phi.
        num_classes: Number of output classes.

    Input: (batch_size, num_objects, object_dim)
    Output: (batch_size, num_classes)
    """

    def __init__(self, object_dim: int, relation_dim: int = 64,
                 hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()

        # g_theta: processes each object pair (concatenated)
        # Input: 2 * object_dim (two objects concatenated)
        # Output: relation_dim
        self.g_theta = nn.Sequential(
            nn.Linear(2 * object_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, relation_dim),
            nn.ReLU(),
        )

        # f_phi: processes the summed relations to produce final output
        # Input: relation_dim (sum over all pairs)
        # Output: num_classes
        self.f_phi = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, objects: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: compute all pairwise relations and aggregate.

        Args:
            objects: (B, N, D) where N is number of objects, D is object_dim.

        Returns:
            (B, num_classes) classification logits.

        Complexity: O(N^2) pairs processed through g_theta.
        """
        batch_size, num_objects, object_dim = objects.shape

        # Create all pairs: for each (i, j), concatenate object_i and object_j
        # Expand objects for pairing
        # obj_i: (B, N, 1, D) -> (B, N, N, D) - repeated along dim 2
        # obj_j: (B, 1, N, D) -> (B, N, N, D) - repeated along dim 1
        obj_i = objects.unsqueeze(2).expand(-1, -1, num_objects, -1)
        obj_j = objects.unsqueeze(1).expand(-1, num_objects, -1, -1)

        # Concatenate pairs: (B, N, N, 2*D)
        pairs = torch.cat([obj_i, obj_j], dim=-1)

        # Reshape for batch processing: (B * N * N, 2*D)
        pairs_flat = pairs.reshape(batch_size * num_objects * num_objects,
                                   2 * object_dim)

        # Apply g_theta to each pair: (B * N^2, relation_dim)
        relations = self.g_theta(pairs_flat)

        # Reshape back: (B, N^2, relation_dim)
        relation_dim = relations.size(-1)
        relations = relations.reshape(batch_size, num_objects * num_objects,
                                      relation_dim)

        # Sum over all pairs: (B, relation_dim)
        aggregated = relations.sum(dim=1)

        # Apply f_phi for final prediction: (B, num_classes)
        output = self.f_phi(aggregated)

        return output


# ============================================================================
# Section 2: Synthetic Relational Task
# ============================================================================

def generate_relational_data(num_samples: int = 1000, num_objects: int = 5,
                             object_dim: int = 4, seed: int = 42):
    """
    Generate synthetic relational reasoning data.

    Task: Given a set of 2D objects (with position x,y and features),
    predict whether the closest pair of objects are in the same "group"
    (determined by their feature values).

    Objects have: [x, y, feature1, feature2, ...]
    Label: 1 if the two closest objects have similar features, 0 otherwise.

    Args:
        num_samples: Number of samples.
        num_objects: Number of objects per sample.
        object_dim: Dimension of each object's feature vector.
        seed: Random seed.

    Returns:
        (inputs, labels) tensors.
    """
    torch.manual_seed(seed)

    objects = torch.randn(num_samples, num_objects, object_dim)

    # Compute pairwise distances using first 2 dims as positions
    positions = objects[:, :, :2]  # (N_samples, N_objects, 2)
    # (N_samples, N_objects, 1, 2) - (N_samples, 1, N_objects, 2)
    diffs = positions.unsqueeze(2) - positions.unsqueeze(1)
    dists = diffs.pow(2).sum(-1)  # (N_samples, N_objects, N_objects)
    # Mask diagonal (self-distance = 0)
    dists += torch.eye(num_objects).unsqueeze(0) * 1e6

    # Find closest pair
    flat_dists = dists.reshape(num_samples, -1)
    min_idx = flat_dists.argmin(dim=1)
    i_idx = min_idx // num_objects
    j_idx = min_idx % num_objects

    # Label: 1 if features (dims 2+) of closest pair are "similar"
    # (same sign of sum of remaining features)
    labels = torch.zeros(num_samples, dtype=torch.long)
    for s in range(num_samples):
        feat_i = objects[s, i_idx[s], 2:].sum()
        feat_j = objects[s, j_idx[s], 2:].sum()
        # Same sign = similar = label 1
        labels[s] = 1 if (feat_i * feat_j > 0) else 0

    return objects, labels


# ============================================================================
# Section 3: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Relation Networks - High-Level Demo")
    print("=" * 60)

    # Configuration
    num_objects = 6
    object_dim = 4
    relation_dim = 64
    hidden_dim = 128
    num_classes = 2
    batch_size = 32

    # Generate data
    train_objects, train_labels = generate_relational_data(
        num_samples=1000, num_objects=num_objects, object_dim=object_dim, seed=42
    )
    val_objects, val_labels = generate_relational_data(
        num_samples=300, num_objects=num_objects, object_dim=object_dim, seed=123
    )

    train_dataset = TensorDataset(train_objects, train_labels)
    val_dataset = TensorDataset(val_objects, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Create model
    model = RelationNetwork(
        object_dim=object_dim,
        relation_dim=relation_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Objects per sample: {num_objects}")
    print(f"Pairs per sample: {num_objects ** 2}")
    print(f"Object dim: {object_dim}")
    print(f"Relation dim: {relation_dim}")

    # Training
    print("\nTraining:")
    for epoch in range(20):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x)
                preds = logits.argmax(dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_y.size(0)

        train_acc = correct / total
        val_acc = val_correct / val_total
        avg_loss = total_loss / len(train_loader)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Show a forward pass
    sample = train_objects[:4]
    output = model(sample)
    print(f"\nForward pass: input {sample.shape} -> output {output.shape}")
    print("Demo complete!")
