"""
Paper 12: Graph Neural Networks - Message Passing
Version A: High-Level PyTorch Implementation

Implements Graph Neural Networks using the message passing paradigm
without external dependencies (no torch_geometric). Uses manual
message passing with scatter-add semantics via index_add_.

Architecture:
    - GraphConvLayer: message -> aggregate -> update using torch operations
    - GNNModel: stack of GraphConvLayers with readout for graph classification
    - Message passing: each node sends its transformed features to neighbors
    - Aggregation: sum of incoming messages
    - Update: combine original features with aggregated messages

Input: node features (num_nodes, feature_dim) + edge_index (2, num_edges)
Output: graph-level prediction (batch_size, num_classes)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================================
# Section 1: Graph Convolution Layer (Message Passing)
# ============================================================================

class GraphConvLayer(nn.Module):
    """
    Graph convolution layer using message passing.

    Implements the message passing neural network (MPNN) framework:
        1. Message: transform sender node features via linear layer
        2. Aggregate: sum messages from all neighbors (scatter-add)
        3. Update: combine node features with aggregated messages

    Args:
        in_features: Input feature dimension per node.
        out_features: Output feature dimension per node.
        bias: Whether to include bias terms.

    Input:
        x: (num_nodes, in_features) node feature matrix.
        edge_index: (2, num_edges) source-target edge pairs.

    Output:
        (num_nodes, out_features) updated node features.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        # Message transformation
        self.message_linear = nn.Linear(in_features, out_features, bias=False)
        # Update transformation (combines self + aggregated neighbor info)
        self.update_linear = nn.Linear(in_features + out_features, out_features,
                                       bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.message_linear.weight)
        nn.init.xavier_uniform_(self.update_linear.weight)
        if self.update_linear.bias is not None:
            nn.init.zeros_(self.update_linear.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: message -> aggregate -> update.

        Args:
            x: (N, in_features) node features.
            edge_index: (2, E) with edge_index[0] = source, edge_index[1] = target.

        Returns:
            (N, out_features) updated node features.
        """
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Step 1: Message - transform source node features
        messages = self.message_linear(x[src])  # (E, out_features)

        # Step 2: Aggregate - sum messages at each target node
        aggregated = torch.zeros(num_nodes, messages.size(1),
                                 device=x.device, dtype=x.dtype)
        aggregated.index_add_(0, dst, messages)  # (N, out_features)

        # Step 3: Update - combine self features with aggregated messages
        combined = torch.cat([x, aggregated], dim=1)  # (N, in + out)
        updated = self.update_linear(combined)  # (N, out_features)

        return updated


# ============================================================================
# Section 2: GNN Model with Graph Readout
# ============================================================================

class GNNModel(nn.Module):
    """
    Graph Neural Network for graph-level classification.

    Architecture:
        Input node features
        -> GraphConvLayer 1 -> ReLU
        -> GraphConvLayer 2 -> ReLU
        -> GraphConvLayer 3 -> ReLU
        -> Global sum pooling (readout)
        -> MLP classifier

    Args:
        node_feature_dim: Input feature dimension per node.
        hidden_dim: Hidden dimension in GNN layers.
        num_classes: Number of graph classes.
        num_layers: Number of GNN layers.

    Input:
        x: (num_nodes, node_feature_dim) node features.
        edge_index: (2, num_edges) edge connectivity.
        batch: (num_nodes,) graph assignment for each node.

    Output:
        (num_graphs, num_classes) logits for graph classification.
    """

    def __init__(self, node_feature_dim: int, hidden_dim: int,
                 num_classes: int, num_layers: int = 3):
        super().__init__()

        self.convs = nn.ModuleList()
        # First layer: input -> hidden
        self.convs.append(GraphConvLayer(node_feature_dim, hidden_dim))
        # Subsequent layers: hidden -> hidden
        for _ in range(num_layers - 1):
            self.convs.append(GraphConvLayer(hidden_dim, hidden_dim))

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                batch: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with message passing and graph-level readout.

        Args:
            x: (N, F) node features for all graphs in the batch.
            edge_index: (2, E) edges for all graphs.
            batch: (N,) integer assigning each node to a graph index.

        Returns:
            (B, num_classes) graph-level predictions.
        """
        # Apply GNN layers with ReLU activation
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))

        # Global sum pooling: sum node features per graph
        num_graphs = batch.max().item() + 1
        graph_features = torch.zeros(num_graphs, x.size(1),
                                     device=x.device, dtype=x.dtype)
        graph_features.index_add_(0, batch, x)  # (B, hidden_dim)

        # Classify each graph
        return self.classifier(graph_features)


# ============================================================================
# Section 3: Synthetic Graph Dataset
# ============================================================================

def generate_synthetic_graphs(num_graphs: int = 200, min_nodes: int = 5,
                              max_nodes: int = 15, feature_dim: int = 8,
                              num_classes: int = 3, seed: int = 42):
    """
    Generate synthetic graphs with labels based on structure.

    Graph types (classes):
        0: Sparse graphs (few edges relative to nodes)
        1: Dense graphs (many edges relative to nodes)
        2: Chain-like graphs (sequential connectivity)

    Args:
        num_graphs: Number of graphs to generate.
        min_nodes: Minimum nodes per graph.
        max_nodes: Maximum nodes per graph.
        feature_dim: Node feature dimension.
        num_classes: Number of graph classes.
        seed: Random seed.

    Returns:
        List of (node_features, edge_index, label) tuples.
    """
    torch.manual_seed(seed)
    graphs = []

    for i in range(num_graphs):
        label = i % num_classes
        num_nodes = torch.randint(min_nodes, max_nodes + 1, (1,)).item()

        # Generate edges based on graph type
        if label == 0:
            # Sparse: each node connects to 1-2 random neighbors
            edges_src, edges_dst = [], []
            for n in range(num_nodes):
                num_neighbors = torch.randint(1, 3, (1,)).item()
                neighbors = torch.randint(0, num_nodes, (num_neighbors,))
                for nb in neighbors:
                    if nb.item() != n:
                        edges_src.append(n)
                        edges_dst.append(nb.item())
                        edges_src.append(nb.item())
                        edges_dst.append(n)

        elif label == 1:
            # Dense: each node connects to ~50% of other nodes
            edges_src, edges_dst = [], []
            for n in range(num_nodes):
                for m in range(num_nodes):
                    if n != m and torch.rand(1).item() > 0.5:
                        edges_src.append(n)
                        edges_dst.append(m)

        else:
            # Chain: sequential with some random shortcuts
            edges_src, edges_dst = [], []
            for n in range(num_nodes - 1):
                edges_src.extend([n, n + 1])
                edges_dst.extend([n + 1, n])
            # Add a few shortcuts
            for _ in range(num_nodes // 3):
                a = torch.randint(0, num_nodes, (1,)).item()
                b = torch.randint(0, num_nodes, (1,)).item()
                if a != b:
                    edges_src.extend([a, b])
                    edges_dst.extend([b, a])

        # Node features: random, with slight bias based on label
        features = torch.randn(num_nodes, feature_dim)
        features[:, 0] += label * 0.5  # Slight class signal in features

        if len(edges_src) == 0:
            # Ensure at least one edge
            edges_src = [0, 1]
            edges_dst = [1, 0]

        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        graphs.append((features, edge_index, label))

    return graphs


def collate_graphs(batch):
    """
    Collate a list of graphs into a single batched graph.

    Combines multiple graphs by:
        - Concatenating node features
        - Offsetting edge indices so they reference correct nodes
        - Creating a batch vector assigning nodes to graphs

    Args:
        batch: List of (features, edge_index, label) tuples.

    Returns:
        (all_features, all_edges, batch_vector, labels) tensors.
    """
    all_features = []
    all_edges = []
    all_labels = []
    batch_vector = []
    node_offset = 0

    for i, (features, edge_index, label) in enumerate(batch):
        num_nodes = features.size(0)
        all_features.append(features)
        all_edges.append(edge_index + node_offset)
        all_labels.append(label)
        batch_vector.append(torch.full((num_nodes,), i, dtype=torch.long))
        node_offset += num_nodes

    return (
        torch.cat(all_features, dim=0),
        torch.cat(all_edges, dim=1),
        torch.cat(batch_vector, dim=0),
        torch.tensor(all_labels, dtype=torch.long),
    )


# ============================================================================
# Section 4: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Graph Neural Networks - High-Level Demo")
    print("=" * 60)

    # Configuration
    feature_dim = 8
    hidden_dim = 32
    num_classes = 3
    num_layers = 3

    # Generate synthetic graphs
    train_graphs = generate_synthetic_graphs(300, feature_dim=feature_dim,
                                             num_classes=num_classes, seed=42)
    val_graphs = generate_synthetic_graphs(100, feature_dim=feature_dim,
                                           num_classes=num_classes, seed=123)

    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True,
                              collate_fn=collate_graphs)
    val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False,
                            collate_fn=collate_graphs)

    # Create model
    model = GNNModel(feature_dim, hidden_dim, num_classes, num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Graph conv layers: {num_layers}")
    print(f"Hidden dim: {hidden_dim}")
    print(f"Training graphs: {len(train_graphs)}")
    print(f"Validation graphs: {len(val_graphs)}")

    # Training loop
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

        train_acc = correct / total
        val_acc = val_correct / val_total
        avg_loss = total_loss / len(train_loader)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print("\nDemo complete!")
