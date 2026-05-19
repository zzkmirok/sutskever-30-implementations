"""
Paper 12: Graph Neural Networks - Message Passing
Version B: From-Scratch PyTorch Implementation

Implements GNN components from first principles:
    1. MessageFunction: linear transform of node features for message creation
    2. Aggregation: manual sum/mean of neighbor messages using adjacency
    3. UpdateFunction: combines node features with aggregated messages
    4. GraphReadout: graph-level prediction via sum pooling

Each component is explicitly separated to show the MPNN framework:
    h_v^(t+1) = U(h_v^(t), AGG({M(h_v^(t), h_u^(t)) : u in N(v)}))

Input: node features (N, F) + edge_index (2, E) + batch vector (N,)
Output: graph-level predictions (B, num_classes)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================================
# Section 1: Message Function
# ============================================================================

class MessageFunction(nn.Module):
    """
    Computes messages from source nodes to target nodes.

    In the simplest form, the message from node u to node v is a linear
    transformation of node u's features: m_{u->v} = W * h_u + b

    More complex variants could also condition on edge features or
    both source and target node features.

    Args:
        in_features: Input node feature dimension.
        message_dim: Output message dimension.

    Input: (N, in_features) node feature matrix, (2, E) edge index
    Output: (E, message_dim) messages for each edge
    """

    def __init__(self, in_features: int, message_dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_features, message_dim))
        self.b = nn.Parameter(torch.zeros(message_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Compute messages along each edge.

        Args:
            x: (N, in_features) node features.
            edge_index: (2, E) source and target node indices.

        Returns:
            (E, message_dim) message for each edge.
        """
        src = edge_index[0]  # Source node indices
        # m_{u->v} = h_u @ W + b
        source_features = x[src]  # (E, in_features)
        messages = source_features @ self.W + self.b  # (E, message_dim)
        return messages


# ============================================================================
# Section 2: Aggregation
# ============================================================================

class Aggregation(nn.Module):
    """
    Aggregates messages at each target node.

    Supports sum and mean aggregation:
        - sum: AGG = sum of all incoming messages
        - mean: AGG = mean of all incoming messages (normalized by degree)

    Mean aggregation is more stable for graphs with varying node degrees.

    Args:
        mode: 'sum' or 'mean' aggregation.

    Input: (E, message_dim) messages, (2, E) edge_index, N total nodes
    Output: (N, message_dim) aggregated messages per node
    """

    def __init__(self, mode: str = "sum"):
        super().__init__()
        assert mode in ("sum", "mean"), f"mode must be 'sum' or 'mean', got {mode}"
        self.mode = mode

    def forward(self, messages: torch.Tensor, edge_index: torch.Tensor,
                num_nodes: int) -> torch.Tensor:
        """
        Aggregate messages at target nodes.

        Args:
            messages: (E, message_dim) messages along edges.
            edge_index: (2, E) source-target edge pairs.
            num_nodes: Total number of nodes N.

        Returns:
            (N, message_dim) aggregated message per node.
        """
        dst = edge_index[1]  # Target node indices
        message_dim = messages.size(1)

        # Sum messages at each target node
        aggregated = torch.zeros(num_nodes, message_dim,
                                 device=messages.device, dtype=messages.dtype)
        aggregated.index_add_(0, dst, messages)

        if self.mode == "mean":
            # Compute degree (number of incoming edges per node)
            degree = torch.zeros(num_nodes, device=messages.device, dtype=messages.dtype)
            degree.index_add_(0, dst, torch.ones(dst.size(0), device=messages.device))
            # Avoid division by zero
            degree = degree.clamp(min=1.0).unsqueeze(1)
            aggregated = aggregated / degree

        return aggregated


# ============================================================================
# Section 3: Update Function
# ============================================================================

class UpdateFunction(nn.Module):
    """
    Updates node features using original features and aggregated messages.

    Implements: h_v^new = sigma(W_self * h_v + W_msg * agg_v + b)

    This combines the node's own information with the information gathered
    from its neighborhood, allowing the node to incorporate local graph structure.

    Args:
        node_dim: Input node feature dimension.
        message_dim: Aggregated message dimension.
        output_dim: Output feature dimension.

    Input: (N, node_dim) node features, (N, message_dim) aggregated messages
    Output: (N, output_dim) updated node features
    """

    def __init__(self, node_dim: int, message_dim: int, output_dim: int):
        super().__init__()
        self.W_self = nn.Parameter(torch.empty(node_dim, output_dim))
        self.W_msg = nn.Parameter(torch.empty(message_dim, output_dim))
        self.b = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.W_self)
        nn.init.xavier_uniform_(self.W_msg)

    def forward(self, node_features: torch.Tensor,
                aggregated: torch.Tensor) -> torch.Tensor:
        """
        Update node representations.

        Args:
            node_features: (N, node_dim) current node features.
            aggregated: (N, message_dim) aggregated neighbor messages.

        Returns:
            (N, output_dim) updated node features.
        """
        # Combine self-information and neighbor information
        h_new = node_features @ self.W_self + aggregated @ self.W_msg + self.b
        return h_new


# ============================================================================
# Section 4: Graph Readout (Pooling)
# ============================================================================

class GraphReadout(nn.Module):
    """
    Graph-level readout via sum pooling and classification.

    Aggregates all node features within each graph to produce a
    fixed-size graph-level representation, then classifies.

    Sum pooling: graph_rep = sum(h_v for v in graph)
    This is invariant to node ordering and handles variable-size graphs.

    Args:
        node_dim: Dimension of final node features.
        num_classes: Number of output classes.

    Input: (N, node_dim) all node features, (N,) batch assignment
    Output: (B, num_classes) graph-level logits
    """

    def __init__(self, node_dim: int, num_classes: int):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(node_dim, node_dim))
        self.b1 = nn.Parameter(torch.zeros(node_dim))
        self.W2 = nn.Parameter(torch.empty(node_dim, num_classes))
        self.b2 = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def forward(self, node_features: torch.Tensor,
                batch: torch.Tensor) -> torch.Tensor:
        """
        Pool node features and classify graphs.

        Args:
            node_features: (N, node_dim) features for all nodes.
            batch: (N,) integer assigning each node to a graph.

        Returns:
            (B, num_classes) logits per graph.
        """
        num_graphs = batch.max().item() + 1
        node_dim = node_features.size(1)

        # Sum pooling: aggregate node features per graph
        graph_rep = torch.zeros(num_graphs, node_dim,
                                device=node_features.device,
                                dtype=node_features.dtype)
        graph_rep.index_add_(0, batch, node_features)

        # Two-layer classifier
        h = F.relu(graph_rep @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        return logits


# ============================================================================
# Section 5: Full GNN From Scratch
# ============================================================================

class GNNFromScratch(nn.Module):
    """
    Complete Graph Neural Network built from scratch components.

    Architecture:
        For each layer:
            messages = MessageFunction(node_features, edge_index)
            aggregated = Aggregation(messages, edge_index)
            node_features = ReLU(UpdateFunction(node_features, aggregated))
        graph_output = GraphReadout(node_features, batch)

    Args:
        node_feature_dim: Input feature dimension per node.
        hidden_dim: Hidden dimension in GNN layers.
        num_classes: Number of output graph classes.
        num_layers: Number of message passing iterations.
        aggregation_mode: 'sum' or 'mean' for neighbor aggregation.

    Input:
        x: (N, node_feature_dim) node features.
        edge_index: (2, E) edges.
        batch: (N,) graph assignment.

    Output:
        (B, num_classes) graph classification logits.
    """

    def __init__(self, node_feature_dim: int, hidden_dim: int,
                 num_classes: int, num_layers: int = 3,
                 aggregation_mode: str = "sum"):
        super().__init__()

        self.message_fns = nn.ModuleList()
        self.aggregations = nn.ModuleList()
        self.update_fns = nn.ModuleList()

        # First layer
        self.message_fns.append(MessageFunction(node_feature_dim, hidden_dim))
        self.aggregations.append(Aggregation(aggregation_mode))
        self.update_fns.append(UpdateFunction(node_feature_dim, hidden_dim, hidden_dim))

        # Subsequent layers
        for _ in range(num_layers - 1):
            self.message_fns.append(MessageFunction(hidden_dim, hidden_dim))
            self.aggregations.append(Aggregation(aggregation_mode))
            self.update_fns.append(UpdateFunction(hidden_dim, hidden_dim, hidden_dim))

        # Readout
        self.readout = GraphReadout(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                batch: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: multiple rounds of message passing then readout.

        Args:
            x: (N, F) node features.
            edge_index: (2, E) edges.
            batch: (N,) batch assignment vector.

        Returns:
            (B, num_classes) graph-level predictions.
        """
        num_nodes = x.size(0)

        for msg_fn, agg_fn, update_fn in zip(
            self.message_fns, self.aggregations, self.update_fns
        ):
            # Message passing round
            messages = msg_fn(x, edge_index)          # (E, hidden)
            aggregated = agg_fn(messages, edge_index, num_nodes)  # (N, hidden)
            x = F.relu(update_fn(x, aggregated))      # (N, hidden)

        # Graph-level prediction
        return self.readout(x, batch)


# ============================================================================
# Section 6: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify GNNFromScratch produces correct outputs.

    Tests:
        1. Output shape is correct
        2. Message passing updates node features
        3. Model can overfit a tiny batch of graphs
        4. Readout handles variable-size graphs
    """
    print("=" * 60)
    print("Verification: GNNFromScratch")
    print("=" * 60)

    torch.manual_seed(42)

    node_feature_dim = 8
    hidden_dim = 16
    num_classes = 3

    model = GNNFromScratch(node_feature_dim, hidden_dim, num_classes,
                           num_layers=2, aggregation_mode="sum")

    # Test 1: Output shape with a simple graph
    # 5 nodes, 6 edges, 1 graph
    x = torch.randn(5, node_feature_dim)
    edge_index = torch.tensor([[0, 1, 1, 2, 3, 4],
                               [1, 0, 2, 1, 4, 3]], dtype=torch.long)
    batch = torch.zeros(5, dtype=torch.long)

    output = model(x, edge_index, batch)
    assert output.shape == (1, num_classes), \
        f"Expected (1, {num_classes}), got {output.shape}"
    print(f"[PASS] Output shape (single graph): {output.shape}")

    # Test 2: Batched graphs with different sizes
    # Graph 0: 3 nodes, Graph 1: 4 nodes
    x_batch = torch.randn(7, node_feature_dim)
    edge_index_batch = torch.tensor([
        [0, 1, 1, 2, 3, 4, 5, 6],
        [1, 0, 2, 1, 4, 3, 6, 5]
    ], dtype=torch.long)
    batch_vec = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.long)

    output_batch = model(x_batch, edge_index_batch, batch_vec)
    assert output_batch.shape == (2, num_classes), \
        f"Expected (2, {num_classes}), got {output_batch.shape}"
    print(f"[PASS] Output shape (2 graphs): {output_batch.shape}")

    # Test 3: Message passing actually changes features
    model.eval()
    x_in = torch.randn(5, node_feature_dim)
    edge_index_test = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    batch_test = torch.zeros(5, dtype=torch.long)

    # Disconnect node 0 from the rest
    edge_index_disconnected = torch.tensor([[1, 2, 3], [2, 3, 4]], dtype=torch.long)
    out_connected = model(x_in, edge_index_test, batch_test)
    out_disconnected = model(x_in, edge_index_disconnected, batch_test)
    diff = (out_connected - out_disconnected).abs().max().item()
    assert diff > 1e-4, "Message passing should change output when connectivity changes"
    print(f"[PASS] Message passing affects output: diff = {diff:.4f}")

    # Test 4: Can overfit a tiny batch
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    # Create 4 tiny graphs with known labels
    x_tiny = torch.randn(12, node_feature_dim)
    edge_index_tiny = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [1, 2, 0, 4, 5, 3, 7, 8, 6, 10, 11, 9]
    ], dtype=torch.long)
    batch_tiny = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
                              dtype=torch.long)
    labels_tiny = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    initial_loss = None
    for step in range(200):
        logits = model(x_tiny, edge_index_tiny, batch_tiny)
        loss = F.cross_entropy(logits, labels_tiny)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.3, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 7: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    # Run verification
    verify_equivalence()
    print()

    # Import data generation from version_a
    from papers.paper_12_graph_neural_networks.version_a_highlevel import (
        generate_synthetic_graphs, collate_graphs
    )

    print("=" * 60)
    print("GNN From Scratch - Training Demo")
    print("=" * 60)

    # Configuration
    feature_dim = 8
    hidden_dim = 32
    num_classes = 3
    num_layers = 3

    # Data
    train_graphs = generate_synthetic_graphs(300, feature_dim=feature_dim,
                                             num_classes=num_classes, seed=42)
    val_graphs = generate_synthetic_graphs(100, feature_dim=feature_dim,
                                           num_classes=num_classes, seed=123)

    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True,
                              collate_fn=collate_graphs)
    val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False,
                            collate_fn=collate_graphs)

    # Model
    model = GNNFromScratch(feature_dim, hidden_dim, num_classes,
                           num_layers=num_layers, aggregation_mode="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Layers: {num_layers}, Hidden: {hidden_dim}")
    print(f"Aggregation: sum")

    # Training
    print("\nTraining:")
    for epoch in range(20):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for features, edge_index, batch_vec, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features, edge_index, batch_vec)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for features, edge_index, batch_vec, labels in val_loader:
                logits = model(features, edge_index, batch_vec)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            train_acc = correct / total
            val_acc = val_correct / val_total
            avg_loss = total_loss / len(train_loader)
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print("\nDemo complete!")
