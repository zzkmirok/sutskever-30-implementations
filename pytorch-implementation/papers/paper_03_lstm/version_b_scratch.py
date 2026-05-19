"""
Paper 03: Understanding LSTM Networks
Version B: From-Scratch PyTorch Implementation

Builds the LSTM cell gate-by-gate from nn.Linear layers, making the
internal mechanics (forget gate, input gate, cell state, output gate)
fully explicit and modifiable.

This mirrors the NumPy implementation in 03_lstm_understanding.ipynb
and the existing myLSTM.py, but restructured for the new framework.

Components:
    1. LSTMCellScratch — explicit gate computation from nn.Linear
    2. LSTMScratch — processes sequences one timestep at a time
    3. LSTMClassifierScratch — full classification model
    4. LSTMLanguageModelScratch — full language model
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: LSTM Cell (from scratch)
# ============================================================================

class LSTMCellScratch(nn.Module):
    """
    Single LSTM cell implementing all four gates from linear layers.

    The LSTM cell maintains two states:
        - h (hidden state): short-term memory, exposed as output
        - c (cell state): long-term memory, gated by forget and input gates

    Gate equations:
        f = σ(W_f · [h_{t-1}, x_t] + b_f)     — forget gate: what to erase from cell
        i = σ(W_i · [h_{t-1}, x_t] + b_i)     — input gate: what new info to store
        g = tanh(W_g · [h_{t-1}, x_t] + b_g)  — candidate values to add
        o = σ(W_o · [h_{t-1}, x_t] + b_o)     — output gate: what to expose

        c_t = f * c_{t-1} + i * g              — update cell state
        h_t = o * tanh(c_t)                    — compute hidden state

    Args:
        input_size: Dimension of input x at each timestep.
        hidden_size: Dimension of hidden state h and cell state c.

    Input: x (B, input_size), h_prev (B, hidden_size), c_prev (B, hidden_size)
    Output: h_next (B, hidden_size), c_next (B, hidden_size)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        # All four gates computed in one linear layer for efficiency
        # Input: concatenation of [x, h_prev] → 4 * hidden_size outputs
        self.gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(
        self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One timestep of LSTM processing.

        Args:
            x: (B, input_size) current input.
            h_prev: (B, hidden_size) previous hidden state.
            c_prev: (B, hidden_size) previous cell state.

        Returns:
            h_next: (B, hidden_size) new hidden state.
            c_next: (B, hidden_size) new cell state.
        """
        # Concatenate input and previous hidden state
        combined = torch.cat([x, h_prev], dim=1)  # (B, input_size + hidden_size)

        # Compute all gates at once, then split
        gates_out = self.gates(combined)  # (B, 4 * hidden_size)
        i_linear, f_linear, g_linear, o_linear = gates_out.chunk(4, dim=1)

        # Apply activations
        i = torch.sigmoid(i_linear)     # Input gate
        f = torch.sigmoid(f_linear)     # Forget gate
        g = torch.tanh(g_linear)        # Candidate values
        o = torch.sigmoid(o_linear)     # Output gate

        # Update cell state: forget old + add new
        c_next = f * c_prev + i * g

        # Compute new hidden state
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


# ============================================================================
# Section 2: Multi-layer LSTM (from scratch)
# ============================================================================

class LSTMScratch(nn.Module):
    """
    Multi-layer LSTM that processes sequences timestep-by-timestep.

    Stacks multiple LSTMCellScratch layers, with optional dropout between layers.
    Processes the input sequence one token at a time through the cell,
    collecting hidden states at each step.

    Args:
        input_size: Dimension of input features at each timestep.
        hidden_size: Hidden state dimension.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout between layers (not applied to last layer).

    Input: x (B, seq_len, input_size)
    Output: output (B, seq_len, hidden_size), (h_n, c_n) final states
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Stack of LSTM cells (first cell takes input_size, rest take hidden_size)
        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            cell_input_size = input_size if layer == 0 else hidden_size
            self.cells.append(LSTMCellScratch(cell_input_size, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(
        self, x: torch.Tensor, hidden: tuple | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Process entire sequence through stacked LSTM cells.

        Args:
            x: (B, seq_len, input_size) input sequence.
            hidden: Optional tuple (h_0, c_0) each of shape (num_layers, B, hidden_size).

        Returns:
            output: (B, seq_len, hidden_size) hidden states from top layer at each step.
            (h_n, c_n): Final hidden/cell states, shape (num_layers, B, hidden_size).
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        # Initialize hidden states if not provided
        if hidden is None:
            h = [torch.zeros(batch_size, self.hidden_size, device=device)
                 for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_size, device=device)
                 for _ in range(self.num_layers)]
        else:
            h = [hidden[0][i] for i in range(self.num_layers)]
            c = [hidden[1][i] for i in range(self.num_layers)]

        # Process sequence one timestep at a time
        outputs = []
        for t in range(seq_len):
            layer_input = x[:, t, :]  # (B, input_size)

            for layer_idx, cell in enumerate(self.cells):
                h[layer_idx], c[layer_idx] = cell(layer_input, h[layer_idx], c[layer_idx])
                layer_input = h[layer_idx]

                # Apply dropout between layers (not after last)
                if self.dropout and layer_idx < self.num_layers - 1:
                    layer_input = self.dropout(layer_input)

            outputs.append(h[-1].unsqueeze(1))  # Top layer hidden state

        # Stack outputs: (B, seq_len, hidden_size)
        output = torch.cat(outputs, dim=1)

        # Stack final states: (num_layers, B, hidden_size)
        h_n = torch.stack(h, dim=0)
        c_n = torch.stack(c, dim=0)

        return output, (h_n, c_n)


# ============================================================================
# Section 3: LSTM Classifier (from scratch)
# ============================================================================

class LSTMClassifierScratch(nn.Module):
    """
    Sequence classifier using from-scratch LSTM.

    Architecture:
        Tokens → Embedding → LSTMScratch → (final hidden) → FC → logits

    Args:
        vocab_size: Vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: LSTM hidden dimension.
        output_size: Number of classes.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate.

    Input: (B, seq_len) token indices
    Output: (B, output_size) class logits
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 256,
        output_size: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = LSTMScratch(embedding_dim, hidden_size, num_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len) input tokens.
        Returns:
            (B, output_size) classification logits.
        """
        embedded = self.dropout(self.embedding(x))  # (B, seq_len, emb_dim)
        output, (h_n, c_n) = self.lstm(embedded)    # h_n: (layers, B, hidden)
        hidden = h_n[-1]                             # Final layer's last hidden state
        return self.fc(self.dropout(hidden))


# ============================================================================
# Section 4: LSTM Language Model (from scratch)
# ============================================================================

class LSTMLanguageModelScratch(nn.Module):
    """
    Language model using from-scratch LSTM.

    Outputs predictions at every timestep for next-token prediction.

    Args:
        vocab_size: Vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: LSTM hidden dimension.
        num_layers: LSTM layers.
        dropout: Dropout rate.

    Input: (B, seq_len) tokens
    Output: (B, seq_len, vocab_size) logits at each position
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = LSTMScratch(embedding_dim, hidden_size, num_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, hidden=None):
        """
        Args:
            x: (B, seq_len) input tokens.
            hidden: Optional initial states.
        Returns:
            logits: (B, seq_len, vocab_size)
            hidden: Final state tuple.
        """
        embedded = self.dropout(self.embedding(x))
        output, hidden = self.lstm(embedded, hidden)
        logits = self.output_proj(self.dropout(output))
        return logits, hidden


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify that LSTMScratch produces valid outputs and matches expected behavior.
    """
    print("=" * 60)
    print("Verification: LSTMScratch")
    print("=" * 60)

    batch_size = 4
    seq_len = 10
    input_size = 32
    hidden_size = 64

    # Test 1: Output shapes
    lstm = LSTMScratch(input_size, hidden_size, num_layers=2)
    x = torch.randn(batch_size, seq_len, input_size)
    output, (h_n, c_n) = lstm(x)
    assert output.shape == (batch_size, seq_len, hidden_size)
    assert h_n.shape == (2, batch_size, hidden_size)
    assert c_n.shape == (2, batch_size, hidden_size)
    print(f"[PASS] Output shape: {output.shape}")
    print(f"[PASS] Hidden state shape: {h_n.shape}")

    # Test 2: Classifier output shape
    vocab_size = 100
    model = LSTMClassifierScratch(vocab_size, embedding_dim=32, hidden_size=64, output_size=3)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits = model(tokens)
    assert logits.shape == (batch_size, 3)
    print(f"[PASS] Classifier output shape: {logits.shape}")

    # Test 3: Can overfit
    model = LSTMClassifierScratch(vocab_size=20, embedding_dim=16, hidden_size=32,
                                   output_size=2, num_layers=1, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randint(1, 20, (4, 8))
    y = torch.tensor([0, 1, 0, 1])

    initial_loss = None
    for _ in range(200):
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.1
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {loss.item():.4f}")

    print("\n" + "=" * 60)
    print("All LSTM verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 6: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    verify_equivalence()

    from core import set_seed, MyTrainer, AccuracyMetric, GenericTask
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)

    # Same demo as Version A for comparison
    vocab_size = 100
    seq_len = 20
    num_samples = 500

    X = torch.randint(1, vocab_size, (num_samples, seq_len))
    y = (X.sum(dim=1) > X.float().mean() * seq_len).long()

    train_ds = TensorDataset(X[:400], y[:400])
    val_ds = TensorDataset(X[400:], y[400:])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    model = LSTMClassifierScratch(vocab_size=vocab_size, output_size=2,
                                   embedding_dim=64, hidden_size=128, num_layers=2)
    task = GenericTask(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metrics=[AccuracyMetric()],
        optimizer_params={"lr": 1e-3},
    )
    print(f"\nParameters: {sum(p.numel() for p in task.model.parameters()):,}")

    trainer = MyTrainer(max_epochs=10)
    trainer.fit(task, train_loader, val_loader)
