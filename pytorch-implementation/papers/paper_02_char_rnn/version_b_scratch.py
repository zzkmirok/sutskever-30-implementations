"""
Paper 02: The Unreasonable Effectiveness of Recurrent Neural Networks (Karpathy)
Version B: From-Scratch PyTorch Implementation

Builds a vanilla RNN cell from nn.Linear, implementing:
    - Forward pass: h_t = tanh(W_xh * x_t + W_hh * h_{t-1} + b_h)
    - Output: y_t = W_hy * h_t + b_y
    - Text generation via autoregressive sampling

This mirrors Karpathy's original min-char-rnn but in PyTorch with autograd.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Vanilla RNN Cell (from scratch)
# ============================================================================

class VanillaRNNCellScratch(nn.Module):
    """
    Minimal vanilla RNN cell: h_t = tanh(W_xh * x_t + W_hh * h_{t-1} + b)

    The simplest possible recurrent unit. Suffers from vanishing gradients
    for long sequences but demonstrates the core recurrence principle.

    Args:
        input_size: Dimension of input at each timestep.
        hidden_size: Dimension of the hidden state.

    Input: x (B, input_size), h_prev (B, hidden_size)
    Output: h_next (B, hidden_size)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_xh = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """One timestep: combine input and previous hidden state."""
        h_next = torch.tanh(self.W_xh(x) + self.W_hh(h_prev))
        return h_next


# ============================================================================
# Section 2: Multi-Layer RNN (from scratch)
# ============================================================================

class VanillaRNNScratch(nn.Module):
    """
    Multi-layer vanilla RNN processing sequences one step at a time.

    Stacks multiple VanillaRNNCellScratch layers with optional dropout.

    Args:
        input_size: Input dimension.
        hidden_size: Hidden state dimension.
        num_layers: Number of stacked RNN layers.
        dropout: Dropout between layers.

    Input: x (B, seq_len, input_size)
    Output: output (B, seq_len, hidden_size), h_n (num_layers, B, hidden_size)
    """

    def __init__(self, input_size: int, hidden_size: int,
                 num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            cell_input = input_size if i == 0 else hidden_size
            self.cells.append(VanillaRNNCellScratch(cell_input, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor, h_0=None):
        batch_size, seq_len, _ = x.shape
        device = x.device

        if h_0 is None:
            h = [torch.zeros(batch_size, self.hidden_size, device=device)
                 for _ in range(self.num_layers)]
        else:
            h = [h_0[i] for i in range(self.num_layers)]

        outputs = []
        for t in range(seq_len):
            layer_input = x[:, t, :]
            for i, cell in enumerate(self.cells):
                h[i] = cell(layer_input, h[i])
                layer_input = h[i]
                if self.dropout and i < self.num_layers - 1:
                    layer_input = self.dropout(layer_input)
            outputs.append(h[-1])

        output = torch.stack(outputs, dim=1)
        h_n = torch.stack(h, dim=0)
        return output, h_n


# ============================================================================
# Section 3: Character RNN Language Model (from scratch)
# ============================================================================

class CharRNNScratch(nn.Module):
    """
    Character-level language model using from-scratch vanilla RNN.

    Args:
        vocab_size: Number of unique characters.
        embedding_dim: Character embedding dimension.
        hidden_size: RNN hidden size.
        num_layers: Number of RNN layers.
        dropout: Dropout rate.

    Input: (B, seq_len) character indices
    Output: (B, seq_len, vocab_size) next-character logits
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 64,
                 hidden_size: int = 256, num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = VanillaRNNScratch(embedding_dim, hidden_size, num_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, hidden=None):
        embedded = self.dropout(self.embedding(x))
        output, hidden = self.rnn(embedded, hidden)
        logits = self.output_proj(self.dropout(output))
        return logits, hidden

    @torch.no_grad()
    def generate(self, start_char: int, length: int = 200,
                 temperature: float = 0.8, device: str = "cpu") -> list[int]:
        """Generate text autoregressively."""
        self.eval()
        generated = [start_char]
        x = torch.tensor([[start_char]], device=device)
        hidden = None

        for _ in range(length - 1):
            logits, hidden = self(x, hidden)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_char = torch.multinomial(probs, 1)
            generated.append(next_char.item())
            x = next_char

        return generated


# ============================================================================
# Section 4: Verification
# ============================================================================

def verify_equivalence():
    print("=" * 60)
    print("Verification: CharRNNScratch (Vanilla RNN)")
    print("=" * 60)

    vocab_size = 26
    batch_size = 4
    seq_len = 20

    model = CharRNNScratch(vocab_size, embedding_dim=16, hidden_size=64,
                            num_layers=2, dropout=0.0)
    model.eval()

    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits, hidden = model(x)
    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert hidden.shape == (2, batch_size, 64)
    print(f"[PASS] Output shape: {logits.shape}")

    # Overfit test
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    y = torch.randint(0, vocab_size, (2, 10))
    x = torch.randint(0, vocab_size, (2, 10))

    initial_loss = None
    for _ in range(200):
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.1
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {loss.item():.4f}")

    # Generation test
    model.eval()
    generated = model.generate(0, length=50)
    assert len(generated) == 50
    print(f"[PASS] Generation: produced {len(generated)} characters")

    print("=" * 60)
    print("All CharRNN tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
