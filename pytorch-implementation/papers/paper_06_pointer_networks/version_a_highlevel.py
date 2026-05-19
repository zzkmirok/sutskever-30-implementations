"""
Paper 06: Pointer Networks (Vinyals et al., 2015)
Version A: High-Level PyTorch Implementation

Architecture:
    - Encoder: nn.LSTM processes input sequence of numbers
    - Decoder: nn.LSTM with Bahdanau-style attention that "points" to input positions
    - At each decoding step, output is a distribution over INPUT positions (not vocab)

Shapes (for sorting N=10 numbers):
    Input sequence:   (batch_size, seq_len, 1)    -- the numbers to sort
    Encoder hidden:   (batch_size, seq_len, hidden_dim)
    Decoder output:   (batch_size, seq_len)        -- indices in sorted order
    Pointer logits:   (batch_size, seq_len)        -- attention scores = pointer

Key Insight:
    Unlike standard seq2seq that outputs from a fixed vocabulary,
    Pointer Networks output a pointer (attention weight) over the INPUT sequence.
    This allows the output dictionary size to vary with input length.

Task:
    Sequence sorting -- input N random numbers, output the indices that sort them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from core import set_seed, get_device


# ============================================================================
# Section 1: Pointer Network (High-Level)
# ============================================================================

class PointerNetwork(nn.Module):
    """
    Pointer Network using nn.LSTM encoder/decoder + attention pointer mechanism.

    The key idea: instead of selecting from a fixed output vocabulary,
    the decoder uses attention scores as a probability distribution over
    the input sequence positions.

    Args:
        input_dim: Dimension of each input element (1 for scalar numbers).
        hidden_dim: LSTM hidden state dimension.
        n_layers: Number of LSTM layers.
    """

    def __init__(self, input_dim: int = 1, hidden_dim: int = 128, n_layers: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Encoder LSTM: processes input sequence
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )

        # Decoder LSTM: generates pointer at each step
        self.decoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )

        # Attention mechanism (Bahdanau-style)
        self.W_enc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor = None,
        max_steps: int = None,
    ) -> torch.Tensor:
        """
        Forward pass with teacher forcing (training) or autoregressive (inference).

        Args:
            inputs: (batch_size, seq_len, input_dim) - the input sequence
            targets: (batch_size, seq_len) - target indices for teacher forcing
            max_steps: Number of decoding steps (defaults to seq_len)

        Returns:
            pointer_logits: (batch_size, max_steps, seq_len) - logits over input positions
        """
        batch_size, seq_len, input_dim = inputs.shape
        if max_steps is None:
            max_steps = seq_len

        # Encode input sequence
        # encoder_outputs: (batch, seq_len, hidden_dim)
        encoder_outputs, (h_n, c_n) = self.encoder(inputs)

        # Pre-compute encoder projections for attention
        # (batch, seq_len, hidden_dim)
        enc_proj = self.W_enc(encoder_outputs)

        # Initialize decoder input (start token = zeros)
        decoder_input = torch.zeros(batch_size, 1, input_dim, device=inputs.device)
        h_dec, c_dec = h_n, c_n

        pointer_logits = []

        for step in range(max_steps):
            # Decoder step
            # decoder_output: (batch, 1, hidden_dim)
            decoder_output, (h_dec, c_dec) = self.decoder(decoder_input, (h_dec, c_dec))

            # Attention: compute pointer scores
            # dec_proj: (batch, 1, hidden_dim)
            dec_proj = self.W_dec(decoder_output)

            # Combine: (batch, seq_len, hidden_dim)
            energy = torch.tanh(enc_proj + dec_proj)

            # Pointer scores: (batch, seq_len)
            scores = self.v(energy).squeeze(-1)
            pointer_logits.append(scores)

            # Teacher forcing: use target index to select next decoder input
            if targets is not None and step < max_steps - 1:
                # Get the input at the target position
                idx = targets[:, step].unsqueeze(1).unsqueeze(2)  # (batch, 1, 1)
                idx = idx.expand(-1, -1, input_dim)  # (batch, 1, input_dim)
                decoder_input = torch.gather(inputs, 1, idx)  # (batch, 1, input_dim)
            else:
                # Greedy: use argmax of pointer to select next input
                ptr = scores.argmax(dim=-1).unsqueeze(1).unsqueeze(2)  # (batch, 1, 1)
                ptr = ptr.expand(-1, -1, input_dim)
                decoder_input = torch.gather(inputs, 1, ptr)

        # Stack: (batch, max_steps, seq_len)
        return torch.stack(pointer_logits, dim=1)

    def greedy_decode(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Greedy autoregressive decoding (no teacher forcing).

        Args:
            inputs: (batch_size, seq_len, input_dim)
        Returns:
            predicted_indices: (batch_size, seq_len) - predicted pointer sequence
        """
        logits = self.forward(inputs, targets=None)
        return logits.argmax(dim=-1)


# ============================================================================
# Section 2: Data Generation (Sorting Task)
# ============================================================================

def generate_sorting_data(n_samples: int = 5000, seq_len: int = 10, seed: int = 42):
    """
    Generate sorting task data: input random numbers, target = sorted indices.

    Example:
        Input:  [0.3, 0.1, 0.9, 0.5]
        Target: [1, 0, 3, 2]  (indices that sort the input ascending)

    Args:
        n_samples: Number of sequences to generate.
        seq_len: Length of each sequence.
        seed: Random seed.

    Returns:
        inputs: (n_samples, seq_len, 1) - random numbers
        targets: (n_samples, seq_len) - sorting indices
    """
    set_seed(seed)
    # Random numbers in [0, 1]
    values = torch.rand(n_samples, seq_len)
    # Target: indices that sort the values
    targets = values.argsort(dim=-1)
    # Reshape inputs for LSTM: (n_samples, seq_len, 1)
    inputs = values.unsqueeze(-1)
    return inputs, targets


# ============================================================================
# Section 3: Training Loop
# ============================================================================

def train_pointer_network(
    model: PointerNetwork,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    device: torch.device = None,
):
    """Train the pointer network with teacher forcing."""
    if device is None:
        device = get_device()

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward with teacher forcing
            # logits: (batch, seq_len, seq_len) - pointer distribution at each step
            logits = model(inputs, targets=targets)

            # Reshape for cross-entropy: (batch*seq_len, seq_len) vs (batch*seq_len,)
            batch_size, seq_len, _ = logits.shape
            loss = criterion(
                logits.reshape(-1, seq_len),
                targets.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # Validation
        if (epoch + 1) % 5 == 0:
            val_acc = evaluate_pointer_network(model, val_loader, device)
            print(
                f"  Epoch {epoch+1:3d} | "
                f"Loss: {total_loss/len(train_loader):.4f} | "
                f"Val Seq Acc: {val_acc:.4f}"
            )


def evaluate_pointer_network(model, loader, device):
    """Compute sequence-level accuracy (entire sequence must be correct)."""
    model.eval()
    correct_seqs = 0
    total_seqs = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predicted = model.greedy_decode(inputs)
            # Sequence accuracy: all positions must match
            correct_seqs += (predicted == targets).all(dim=-1).sum().item()
            total_seqs += targets.size(0)
    return correct_seqs / total_seqs if total_seqs > 0 else 0.0


# ============================================================================
# Section 4: Main Demo
# ============================================================================

def main():
    """
    Demo: Train a Pointer Network to sort sequences of random numbers.
    The network learns to output indices that sort the input.
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    seq_len = 8
    print(f"\nTask: Sort sequences of {seq_len} random numbers")
    print("Input: random numbers; Output: indices that sort them ascending\n")

    # Generate data
    inputs, targets = generate_sorting_data(n_samples=5000, seq_len=seq_len)
    n_train = 4000

    train_loader = DataLoader(
        TensorDataset(inputs[:n_train], targets[:n_train]),
        batch_size=64, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(inputs[n_train:], targets[n_train:]),
        batch_size=64, shuffle=False,
    )

    # Build model
    model = PointerNetwork(input_dim=1, hidden_dim=128, n_layers=1)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    print("\n--- Training ---")
    train_pointer_network(model, train_loader, val_loader, epochs=40, lr=1e-3, device=device)

    # Final evaluation
    print("\n--- Final Evaluation ---")
    model.eval()
    with torch.no_grad():
        sample_inputs = inputs[n_train:n_train+5].to(device)
        sample_targets = targets[n_train:n_train+5]
        predictions = model.greedy_decode(sample_inputs).cpu()

    print("\nSample predictions:")
    for i in range(5):
        vals = sample_inputs[i, :, 0].cpu().tolist()
        pred = predictions[i].tolist()
        true = sample_targets[i].tolist()
        correct = "CORRECT" if pred == true else "WRONG"
        print(f"  Input values: [{', '.join(f'{v:.2f}' for v in vals)}]")
        print(f"  Predicted order: {pred}")
        print(f"  True order:      {true}  [{correct}]")
        print()

    final_acc = evaluate_pointer_network(model, val_loader, device)
    print(f"Final sequence accuracy: {final_acc:.4f}")


if __name__ == "__main__":
    main()
