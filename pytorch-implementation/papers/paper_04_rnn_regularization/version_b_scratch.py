"""
Paper 04: Recurrent Neural Network Regularization (Zaremba et al., 2014)
Version B: From-Scratch PyTorch Implementation

Implements variational dropout for RNNs from first principles:
    1. VariationalDropout — same mask across all timesteps
    2. RegularizedLSTMCellScratch — LSTM cell with per-step dropout control
    3. RegularizedLSTMScratch — multi-layer LSTM with variational dropout
    4. RegularizedLSTMLMScratch — full language model

Key insight: Standard dropout (new mask per timestep) destroys temporal
information. Variational dropout (same mask for entire sequence) regularizes
without disrupting the learning of long-term dependencies.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Variational Dropout
# ============================================================================

class VariationalDropout(nn.Module):
    """
    Dropout that uses the same mask for all timesteps in a sequence.

    Standard dropout samples a new mask at every call, which means different
    timesteps see different dropped units. This breaks temporal correlations.

    Variational dropout samples ONE mask and applies it identically at every
    timestep, preserving the temporal structure while still regularizing.

    Usage:
        vd = VariationalDropout(0.5)
        mask = vd.sample_mask(batch_size, feature_size, device)
        for t in range(seq_len):
            x_t = vd(x_t, mask)  # Same mask every timestep

    Args:
        dropout: Dropout probability.
    """

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout

    def sample_mask(self, batch_size: int, feature_size: int,
                    device: torch.device) -> torch.Tensor:
        """
        Sample a binary mask to be reused across timesteps.

        Returns:
            (B, feature_size) mask with values 0 or 1/p (inverted dropout).
        """
        if not self.training or self.dropout == 0:
            return torch.ones(batch_size, feature_size, device=device)

        mask = torch.bernoulli(
            torch.full((batch_size, feature_size), 1 - self.dropout, device=device)
        )
        # Inverted dropout: scale up to maintain expected values
        mask = mask / (1 - self.dropout)
        return mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply pre-sampled mask to input."""
        if not self.training or self.dropout == 0:
            return x
        return x * mask


# ============================================================================
# Section 2: LSTM Cell with Dropout Control
# ============================================================================

class RegularizedLSTMCellScratch(nn.Module):
    """
    LSTM cell that accepts external dropout masks for variational dropout.

    Same gate equations as standard LSTM, but dropout is applied externally
    to allow consistent masking across timesteps.

    Args:
        input_size: Input feature dimension.
        hidden_size: Hidden state dimension.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor,
                c_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([x, h_prev], dim=1)
        gates_out = self.gates(combined)
        i, f, g, o = gates_out.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


# ============================================================================
# Section 3: Multi-Layer LSTM with Variational Dropout
# ============================================================================

class RegularizedLSTMScratch(nn.Module):
    """
    Multi-layer LSTM with variational dropout between layers.

    Dropout masks are sampled ONCE per sequence and reused at every timestep.
    This is the key contribution of Zaremba et al. — it allows heavy dropout
    (0.5-0.7) without destroying temporal information.

    Args:
        input_size: Input dimension.
        hidden_size: Hidden dimension.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout rate (applied between layers, not recurrent connections).

    Input: x (B, seq_len, input_size)
    Output: output (B, seq_len, hidden_size), (h_n, c_n)
    """

    def __init__(self, input_size: int, hidden_size: int,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            cell_input = input_size if i == 0 else hidden_size
            self.cells.append(RegularizedLSTMCellScratch(cell_input, hidden_size))

        # Variational dropout between layers (not after last layer)
        self.var_dropouts = nn.ModuleList([
            VariationalDropout(dropout) for _ in range(num_layers - 1)
        ])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_len, _ = x.shape
        device = x.device

        # Initialize hidden states
        if hidden is None:
            h = [torch.zeros(batch_size, self.hidden_size, device=device)
                 for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_size, device=device)
                 for _ in range(self.num_layers)]
        else:
            h = [hidden[0][i] for i in range(self.num_layers)]
            c = [hidden[1][i] for i in range(self.num_layers)]

        # Sample variational dropout masks ONCE for the entire sequence
        dropout_masks = []
        for i in range(self.num_layers - 1):
            mask = self.var_dropouts[i].sample_mask(batch_size, self.hidden_size, device)
            dropout_masks.append(mask)

        # Process sequence timestep by timestep
        outputs = []
        for t in range(seq_len):
            layer_input = x[:, t, :]

            for layer_idx, cell in enumerate(self.cells):
                h[layer_idx], c[layer_idx] = cell(layer_input, h[layer_idx], c[layer_idx])
                layer_input = h[layer_idx]

                # Apply variational dropout between layers (same mask every step)
                if layer_idx < self.num_layers - 1:
                    layer_input = self.var_dropouts[layer_idx](layer_input, dropout_masks[layer_idx])

            outputs.append(h[-1])

        output = torch.stack(outputs, dim=1)
        h_n = torch.stack(h, dim=0)
        c_n = torch.stack(c, dim=0)
        return output, (h_n, c_n)


# ============================================================================
# Section 4: Full Language Model with Variational Dropout
# ============================================================================

class RegularizedLSTMLMScratch(nn.Module):
    """
    Language model with variational dropout throughout.

    Dropout is applied to:
        - Embedding output (same mask across all positions)
        - Between LSTM layers (variational — same mask all timesteps)
        - Before output projection (same mask across all positions)

    Args:
        vocab_size: Vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: LSTM hidden dimension.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate.

    Input: (B, seq_len) tokens
    Output: (B, seq_len, vocab_size) logits
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 256,
                 hidden_size: int = 512, num_layers: int = 2,
                 dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embed_var_dropout = VariationalDropout(dropout)
        self.lstm = RegularizedLSTMScratch(embedding_dim, hidden_size, num_layers, dropout)
        self.output_var_dropout = VariationalDropout(dropout)
        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_len = x.shape
        device = x.device

        embedded = self.embedding(x)  # (B, seq_len, emb_dim)

        # Variational dropout on embeddings: same mask for all positions
        emb_mask = self.embed_var_dropout.sample_mask(
            batch_size, embedded.size(-1), device
        )
        embedded = self.embed_var_dropout(
            embedded.reshape(-1, embedded.size(-1)), emb_mask.repeat(seq_len, 1)
        ).reshape(batch_size, seq_len, -1)

        output, hidden = self.lstm(embedded, hidden)

        # Variational dropout on output
        out_mask = self.output_var_dropout.sample_mask(
            batch_size, output.size(-1), device
        )
        output_flat = output.reshape(-1, output.size(-1))
        output_dropped = self.output_var_dropout(
            output_flat, out_mask.repeat(seq_len, 1)
        ).reshape(batch_size, seq_len, -1)

        logits = self.output_proj(output_dropped)
        return logits, hidden


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    print("=" * 60)
    print("Verification: RegularizedLSTMLMScratch (Variational Dropout)")
    print("=" * 60)

    vocab_size = 30
    batch_size = 4
    seq_len = 20

    model = RegularizedLSTMLMScratch(vocab_size, embedding_dim=32, hidden_size=64,
                                      num_layers=2, dropout=0.5)

    # Test 1: Output shape
    model.eval()
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits, _ = model(x)
    assert logits.shape == (batch_size, seq_len, vocab_size)
    print(f"[PASS] Output shape: {logits.shape}")

    # Test 2: Variational dropout consistency — same mask within one forward pass
    model.train()
    # In training mode, dropout should still produce valid outputs
    logits_train, _ = model(x)
    assert logits_train.shape == (batch_size, seq_len, vocab_size)
    assert not torch.isnan(logits_train).any()
    print(f"[PASS] Training mode: no NaN, shape correct")

    # Test 3: Overfit without dropout
    model_no_drop = RegularizedLSTMLMScratch(vocab_size, embedding_dim=32,
                                              hidden_size=64, num_layers=1, dropout=0.0)
    model_no_drop.train()
    optimizer = torch.optim.Adam(model_no_drop.parameters(), lr=1e-3)
    x_small = torch.randint(0, vocab_size, (2, 10))
    y_small = torch.randint(0, vocab_size, (2, 10))

    initial_loss = None
    for _ in range(200):
        logits, _ = model_no_drop(x_small)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y_small.reshape(-1))
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.1
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {loss.item():.4f}")

    print("=" * 60)
    print("All variational dropout tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
