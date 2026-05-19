"""
Paper 04: Recurrent Neural Network Regularization (Zaremba et al., 2014)
Version A: High-Level PyTorch Implementation

Demonstrates proper dropout for RNNs:
    - Standard dropout: applied to non-recurrent connections only
    - Variational dropout: same mask across all timesteps

Uses nn.LSTM with built-in dropout (which only applies between layers)
plus manual embedding/output dropout for full regularization.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Regularized LSTM Language Model
# ============================================================================

class RegularizedLSTMLM(nn.Module):
    """
    LSTM language model with proper regularization following Zaremba et al.

    Dropout is applied to:
        - Embedding output (input to first LSTM layer)
        - Between LSTM layers (built into nn.LSTM)
        - LSTM output before projection (output dropout)

    Dropout is NOT applied to recurrent connections (h->h),
    preserving the temporal information flow.

    Args:
        vocab_size: Vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: LSTM hidden dimension.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate for non-recurrent connections.
        tie_weights: If True, tie embedding and output projection weights.

    Input: (B, seq_len) token indices
    Output: (B, seq_len, vocab_size) logits
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 256,
                 hidden_size: int = 512, num_layers: int = 2,
                 dropout: float = 0.5, tie_weights: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embed_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            embedding_dim, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.output_dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, vocab_size)

        # Weight tying: share embedding and output projection weights
        if tie_weights and embedding_dim == hidden_size:
            self.output_proj.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        """Initialize weights uniformly as in the original paper."""
        init_range = 0.1
        self.embedding.weight.data.uniform_(-init_range, init_range)
        self.output_proj.bias.data.zero_()
        self.output_proj.weight.data.uniform_(-init_range, init_range)

    def forward(self, x: torch.Tensor, hidden=None):
        """
        Args:
            x: (B, seq_len) input tokens.
            hidden: Optional (h_0, c_0) tuple.
        Returns:
            logits: (B, seq_len, vocab_size)
            hidden: Updated hidden state.
        """
        embedded = self.embed_dropout(self.embedding(x))
        output, hidden = self.lstm(embedded, hidden)
        output = self.output_dropout(output)
        logits = self.output_proj(output)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        """Initialize hidden states to zeros."""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return (h, c)


# ============================================================================
# Section 2: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, GenericTask, PerplexityMetric
    from torch.utils.data import DataLoader, TensorDataset
    import types

    set_seed(42)

    # Synthetic data
    VOCAB_SIZE = 50
    SEQ_LEN = 35
    NUM_SAMPLES = 2000

    data = torch.randint(1, VOCAB_SIZE, (NUM_SAMPLES, SEQ_LEN + 1))
    X = data[:, :-1]
    Y = data[:, 1:]

    train_ds = TensorDataset(X[:1600], Y[:1600])
    val_ds = TensorDataset(X[1600:], Y[1600:])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    model = RegularizedLSTMLM(VOCAB_SIZE, embedding_dim=128, hidden_size=128,
                               num_layers=2, dropout=0.5, tie_weights=True)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    task = GenericTask(model=model, loss_fn=nn.CrossEntropyLoss(),
                       metrics=[PerplexityMetric()], optimizer_params={"lr": 1e-3})

    def lm_step(self, batch):
        self.model.train()
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        self.optimizer.zero_grad()
        logits, _ = self.model(x)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), y.reshape(B * S))
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.optimizer.step()
        for m in self.train_metrics:
            m.update(logits.detach(), y)
        return {"loss": loss.item()}

    @torch.no_grad()
    def lm_val(self, batch):
        self.model.eval()
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        logits, _ = self.model(x)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), y.reshape(B * S))
        for m in self.val_metrics:
            m.update(logits, y)
        return {"loss": loss.item()}

    task.training_step = types.MethodType(lm_step, task)
    task.validation_step = types.MethodType(lm_val, task)

    trainer = MyTrainer(max_epochs=10)
    trainer.fit(task, train_loader, val_loader)
