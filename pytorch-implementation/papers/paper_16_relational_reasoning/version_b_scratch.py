"""
Paper 16: Relational Reasoning (Relation Networks)
Version B: From-Scratch PyTorch Implementation

Builds the Relation Network from primitive components:
    1. PairwiseRelationFunction: nn.Linear layers processing concatenated object pairs
    2. Aggregation: sum over all O(n^2) relation outputs
    3. RelationNetworkScratch: full model combining pair processing and classification

The core insight is that relational reasoning can be decomposed into:
    r = f_phi(SUM_{i,j} g_theta(o_i, o_j))
where g_theta discovers relations and f_phi reasons about the aggregate.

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
# Section 1: Pairwise Relation Function (g_theta)
# ============================================================================

class PairwiseRelationFunction(nn.Module):
    """
    Processes a concatenated pair of objects to produce a relation vector.

    This is g_theta in the Relation Network paper. It takes a pair of
    object representations and outputs a vector capturing the relationship
    between them. The function is shared across all pairs.

    Architecture: Linear -> ReLU -> Linear -> ReLU -> Linear -> ReLU

    Args:
        input_dim: Dimension of concatenated pair (2 * object_dim).
        hidden_dim: Hidden layer dimension.
        output_dim: Relation vector dimension.

    Input: (batch_of_pairs, 2 * object_dim)
    Output: (batch_of_pairs, output_dim)
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        # Three-layer MLP with ReLU activations
        self.W1 = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.W2 = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(hidden_dim))
        self.W3 = nn.Parameter(torch.empty(hidden_dim, output_dim))
        self.b3 = nn.Parameter(torch.zeros(output_dim))

        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.xavier_uniform_(self.W3)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        """
        Process object pairs through MLP.

        Args:
            pairs: (*, 2 * object_dim) concatenated object pairs.

        Returns:
            (*, output_dim) relation vectors.
        """
        h = F.relu(pairs @ self.W1 + self.b1)
        h = F.relu(h @ self.W2 + self.b2)
        h = F.relu(h @ self.W3 + self.b3)
        return h


# ============================================================================
# Section 2: Relation Aggregation
# ============================================================================

class RelationAggregation(nn.Module):
    """
    Aggregates relation vectors over all object pairs.

    Performs summation over the N^2 relation vectors to produce a single
    fixed-size representation. Sum is used because:
        - It's permutation invariant (order of pairs doesn't matter)
        - It preserves information from all pairs
        - It handles variable numbers of objects

    Input: (batch_size, num_pairs, relation_dim)
    Output: (batch_size, relation_dim)
    """

    def __init__(self):
        super().__init__()

    def forward(self, relations: torch.Tensor) -> torch.Tensor:
        """
        Sum-aggregate all relation vectors.

        Args:
            relations: (B, N^2, relation_dim) relation vectors for all pairs.

        Returns:
            (B, relation_dim) aggregated relation representation.
        """
        return relations.sum(dim=1)


# ============================================================================
# Section 3: Output Network (f_phi)
# ============================================================================

class OutputNetwork(nn.Module):
    """
    Maps aggregated relations to final predictions (f_phi).

    Takes the sum of all pairwise relations and produces class logits.
    This network reasons about the global relational structure.

    Args:
        input_dim: Relation dimension (from aggregation).
        hidden_dim: Hidden layer size.
        num_classes: Number of output classes.

    Input: (batch_size, input_dim)
    Output: (batch_size, num_classes)
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.W2 = nn.Parameter(torch.empty(hidden_dim, hidden_dim // 2))
        self.b2 = nn.Parameter(torch.zeros(hidden_dim // 2))
        self.W3 = nn.Parameter(torch.empty(hidden_dim // 2, num_classes))
        self.b3 = nn.Parameter(torch.zeros(num_classes))

        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.xavier_uniform_(self.W3)

    def forward(self, aggregated: torch.Tensor) -> torch.Tensor:
        """
        Map aggregated relations to class predictions.

        Args:
            aggregated: (B, input_dim) summed relation vectors.

        Returns:
            (B, num_classes) output logits.
        """
        h = F.relu(aggregated @ self.W1 + self.b1)
        h = F.relu(h @ self.W2 + self.b2)
        logits = h @ self.W3 + self.b3
        return logits


# ============================================================================
# Section 4: Full Relation Network From Scratch
# ============================================================================

class RelationNetworkScratch(nn.Module):
    """
    Complete Relation Network built from scratch components.

    Full pipeline:
        1. Generate all N^2 object pairs (including self-pairs)
        2. Concatenate each pair: [o_i; o_j]
        3. Process through PairwiseRelationFunction (g_theta)
        4. Sum-aggregate all relation vectors
        5. Process through OutputNetwork (f_phi)

    The model learns WHAT constitutes a relation (g_theta) and
    HOW to reason about the collection of relations (f_phi).

    Args:
        object_dim: Feature dimension of each object.
        relation_dim: Output dimension of g_theta.
        hidden_dim: Hidden dimension in g_theta and f_phi.
        num_classes: Number of output classes.

    Input: (batch_size, num_objects, object_dim)
    Output: (batch_size, num_classes)
    """

    def __init__(self, object_dim: int, relation_dim: int = 64,
                 hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()

        self.object_dim = object_dim
        self.relation_dim = relation_dim

        # g_theta: pair -> relation
        self.g_theta = PairwiseRelationFunction(
            input_dim=2 * object_dim,
            hidden_dim=hidden_dim,
            output_dim=relation_dim,
        )

        # Aggregation: sum over pairs
        self.aggregation = RelationAggregation()

        # f_phi: aggregated relations -> prediction
        self.f_phi = OutputNetwork(
            input_dim=relation_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )

    def _create_pairs(self, objects: torch.Tensor) -> torch.Tensor:
        """
        Create all N^2 object pairs by concatenation.

        Args:
            objects: (B, N, D) object features.

        Returns:
            (B, N^2, 2*D) all pairs concatenated.
        """
        batch_size, num_objects, object_dim = objects.shape

        # Repeat each object N times for pairing
        # obj_i[b, i, j, :] = objects[b, i, :]  (repeated across j)
        obj_i = objects.unsqueeze(2).expand(-1, -1, num_objects, -1)
        # obj_j[b, i, j, :] = objects[b, j, :]  (repeated across i)
        obj_j = objects.unsqueeze(1).expand(-1, num_objects, -1, -1)

        # Concatenate: (B, N, N, 2D) -> (B, N^2, 2D)
        pairs = torch.cat([obj_i, obj_j], dim=-1)
        pairs = pairs.reshape(batch_size, num_objects * num_objects, 2 * object_dim)

        return pairs

    def forward(self, objects: torch.Tensor) -> torch.Tensor:
        """
        Full relational reasoning forward pass.

        Args:
            objects: (B, N, D) set of object features.

        Returns:
            (B, num_classes) classification logits.
        """
        batch_size = objects.size(0)
        num_objects = objects.size(1)

        # Step 1-2: Create all pairs
        pairs = self._create_pairs(objects)  # (B, N^2, 2D)

        # Step 3: Process each pair through g_theta
        pairs_flat = pairs.reshape(-1, 2 * self.object_dim)  # (B*N^2, 2D)
        relations_flat = self.g_theta(pairs_flat)  # (B*N^2, relation_dim)
        relations = relations_flat.reshape(batch_size,
                                           num_objects * num_objects,
                                           self.relation_dim)

        # Step 4: Aggregate relations
        aggregated = self.aggregation(relations)  # (B, relation_dim)

        # Step 5: Final prediction
        output = self.f_phi(aggregated)  # (B, num_classes)

        return output


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify RelationNetworkScratch produces correct outputs.

    Tests:
        1. Output shape is correct
        2. Pair generation creates N^2 pairs
        3. Output is permutation-sensitive (different object orders -> different output)
        4. Model can overfit a tiny batch
    """
    print("=" * 60)
    print("Verification: RelationNetworkScratch")
    print("=" * 60)

    torch.manual_seed(42)

    object_dim = 4
    num_objects = 5
    relation_dim = 32
    hidden_dim = 64
    num_classes = 2

    model = RelationNetworkScratch(
        object_dim=object_dim,
        relation_dim=relation_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
    )

    # Test 1: Output shape
    batch_size = 8
    x = torch.randn(batch_size, num_objects, object_dim)
    output = model(x)
    assert output.shape == (batch_size, num_classes), \
        f"Expected {(batch_size, num_classes)}, got {output.shape}"
    print(f"[PASS] Output shape: {output.shape}")

    # Test 2: Pair generation
    pairs = model._create_pairs(x)
    expected_pairs = num_objects * num_objects
    assert pairs.shape == (batch_size, expected_pairs, 2 * object_dim), \
        f"Expected {(batch_size, expected_pairs, 2 * object_dim)}, got {pairs.shape}"
    print(f"[PASS] Pairs shape: {pairs.shape} ({expected_pairs} pairs)")

    # Test 3: Different inputs produce different outputs
    model.eval()
    x1 = torch.randn(4, num_objects, object_dim)
    x2 = torch.randn(4, num_objects, object_dim)
    out1 = model(x1)
    out2 = model(x2)
    diff = (out1 - out2).abs().max().item()
    assert diff > 1e-3, f"Different inputs should produce different outputs, diff={diff}"
    print(f"[PASS] Different inputs -> different outputs: max diff = {diff:.4f}")

    # Test 4: Model can overfit a tiny batch
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_tiny = torch.randn(8, num_objects, object_dim)
    y_tiny = torch.randint(0, num_classes, (8,))

    initial_loss = None
    for step in range(200):
        logits = model(x_tiny)
        loss = F.cross_entropy(logits, y_tiny)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.3, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 5: Verify pair content is correct
    x_check = torch.arange(12).float().reshape(1, 3, 4)  # 1 batch, 3 objects, 4 dims
    pairs_check = model._create_pairs(x_check)  # (1, 9, 8)
    # Pair (0,1) should be [obj0; obj1] = [0,1,2,3,4,5,6,7]
    pair_01 = pairs_check[0, 1]  # index 0*3+1=1
    expected = torch.tensor([0., 1., 2., 3., 4., 5., 6., 7.])
    assert torch.allclose(pair_01, expected), \
        f"Pair (0,1) incorrect: {pair_01} vs {expected}"
    print(f"[PASS] Pair content verified: pair(0,1) = [obj_0; obj_1]")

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

    # Import data generation from version_a
    from papers.paper_16_relational_reasoning.version_a_highlevel import (
        generate_relational_data
    )

    print("=" * 60)
    print("Relation Network From Scratch - Training Demo")
    print("=" * 60)

    # Configuration
    num_objects = 6
    object_dim = 4
    relation_dim = 64
    hidden_dim = 128
    num_classes = 2
    batch_size = 32

    # Data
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

    # Model
    model = RelationNetworkScratch(
        object_dim=object_dim,
        relation_dim=relation_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Objects: {num_objects}, Pairs: {num_objects**2}")
    print(f"Object dim: {object_dim}, Relation dim: {relation_dim}")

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

        if (epoch + 1) % 5 == 0 or epoch == 0:
            train_acc = correct / total
            val_acc = val_correct / val_total
            avg_loss = total_loss / len(train_loader)
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print("\nDemo complete!")
