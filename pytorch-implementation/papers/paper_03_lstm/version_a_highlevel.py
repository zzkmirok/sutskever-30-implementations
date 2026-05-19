"""
Paper 03: Understanding LSTM Networks
Version A: High-Level PyTorch Implementation

Uses nn.LSTM (PyTorch's optimized, fused LSTM) for sequence classification.
Demonstrates how to use the built-in LSTM for real tasks with minimal code.

Architecture:
    Embedding → nn.LSTM (multi-layer, bidirectional optional) → FC → output

This is the production-ready approach: fast, well-tested, supports
packed sequences, multiple layers, bidirectional processing, and dropout.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: LSTM Classifier using nn.LSTM
# ============================================================================

class LSTMClassifier(nn.Module):
    """
    Sequence classifier using PyTorch's built-in nn.LSTM.

    Architecture:
        Input tokens → Embedding → LSTM → (take final hidden state) → FC → logits

    Supports:
        - Multi-layer stacking (num_layers)
        - Bidirectional processing (doubles hidden state)
        - Dropout between layers

    Args:
        vocab_size: Number of tokens in vocabulary.
        embedding_dim: Dimension of word embeddings.
        hidden_size: LSTM hidden state dimension.
        output_size: Number of output classes.
        num_layers: Number of stacked LSTM layers.
        bidirectional: If True, use bidirectional LSTM.
        dropout: Dropout between LSTM layers (only if num_layers > 1).
        pad_idx: Padding token index (embedding won't update for this).

    Input: (batch_size, seq_len) token indices
    Output: (batch_size, output_size) class logits
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 256,
        output_size: int = 2,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Embedding layer (frozen for padding token)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)

        # PyTorch's fused LSTM — much faster than manual cell-by-cell processing
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Classification head
        fc_input_size = hidden_size * self.num_directions
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_input_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, seq_len) input token indices.

        Returns:
            (B, output_size) classification logits.
        """
        # Embed tokens: (B, seq_len) → (B, seq_len, embedding_dim)
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)

        # LSTM forward: output shape (B, seq_len, hidden_size * num_directions)
        # h_n shape: (num_layers * num_directions, B, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(embedded)

        # Use final hidden state for classification
        # For bidirectional: concatenate forward and backward final hidden states
        if self.bidirectional:
            # h_n[-2] is forward final, h_n[-1] is backward final
            hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, hidden_size * 2)
        else:
            hidden = h_n[-1]  # (B, hidden_size)

        # Classify
        output = self.fc(self.dropout(hidden))
        return output


# ============================================================================
# Section 2: LSTM Language Model (next-token prediction)
# ============================================================================

class LSTMLanguageModel(nn.Module):
    """
    LSTM-based language model for next-token prediction.

    Architecture:
        Input tokens → Embedding → LSTM → Linear → logits (at every timestep)

    Unlike the classifier, this outputs predictions at every position,
    making it suitable for text generation.

    Args:
        vocab_size: Number of tokens.
        embedding_dim: Embedding dimension.
        hidden_size: LSTM hidden dimension.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate.

    Input: (B, seq_len) token indices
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
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, hidden=None):
        """
        Forward pass.

        Args:
            x: (B, seq_len) input tokens.
            hidden: Optional initial hidden state tuple (h_0, c_0).

        Returns:
            logits: (B, seq_len, vocab_size)
            hidden: Final hidden state tuple for continuation.
        """
        embedded = self.dropout(self.embedding(x))
        lstm_out, hidden = self.lstm(embedded, hidden)
        logits = self.output_proj(self.dropout(lstm_out))
        return logits, hidden


# ============================================================================
# Section 3: Task Factory
# ============================================================================

def create_classification_task(vocab_size: int, output_size: int = 2,
                                device: str | None = None, **model_kwargs):
    """Create a GenericTask for LSTM text classification."""
    from core import GenericTask, AccuracyMetric

    model = LSTMClassifier(vocab_size=vocab_size, output_size=output_size, **model_kwargs)
    return GenericTask(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        metrics=[AccuracyMetric()],
        device=device,
        optimizer_params={"lr": 1e-3},
    )


# ============================================================================
# Section 4: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, AccuracyMetric, GenericTask
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)

    # Synthetic binary classification task
    vocab_size = 100
    seq_len = 20
    num_samples = 500

    X = torch.randint(1, vocab_size, (num_samples, seq_len))
    # Label based on sum of tokens (simple pattern)
    y = (X.sum(dim=1) > X.float().mean() * seq_len).long()

    train_ds = TensorDataset(X[:400], y[:400])
    val_ds = TensorDataset(X[400:], y[400:])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    task = create_classification_task(vocab_size=vocab_size, output_size=2)
    print(f"Parameters: {sum(p.numel() for p in task.model.parameters()):,}")

    trainer = MyTrainer(max_epochs=10)
    trainer.fit(task, train_loader, val_loader)
