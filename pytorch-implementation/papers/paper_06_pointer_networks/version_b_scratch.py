"""
Paper 06: Pointer Networks (Vinyals et al., 2015)
Version B: From-Scratch Implementation

Architecture (built from nn.Linear/nn.Module fundamentals):
    - EncoderLSTM: Manual LSTM cell with forget/input/output gates using nn.Linear
    - DecoderLSTM: Same manual LSTM + attention mechanism for pointing
    - Attention: W1*encoder_output + W2*decoder_hidden -> tanh -> v -> scores
    - At each step, output is a POSITION INDEX into the input sequence

Shapes (sorting N=10 numbers):
    Input:            (batch, seq_len, 1)
    Encoder states:   (batch, seq_len, hidden_dim)
    Decoder hidden:   (batch, hidden_dim)
    Pointer logits:   (batch, seq_len)     -- one distribution per decode step

Key Insight:
    The pointer mechanism uses attention scores directly as the output
    distribution, rather than projecting to a fixed vocabulary. This makes
    the output dictionary size dynamic (equal to input length).

Task:
    Sequence sorting -- input random numbers, output sorted indices.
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
# Section 1: LSTM Cell from Scratch
# ============================================================================

class LSTMCellScratch(nn.Module):
    """
    LSTM cell built from nn.Linear layers.

    Gates:
        f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)   -- forget gate
        i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)   -- input gate
        g_t = tanh(W_g * [h_{t-1}, x_t] + b_g)      -- candidate cell
        o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)    -- output gate
        c_t = f_t * c_{t-1} + i_t * g_t
        h_t = o_t * tanh(c_t)

    Args:
        input_size: Dimension of input at each timestep.
        hidden_size: Dimension of hidden state and cell state.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        # Combined projection for all 4 gates: [f, i, g, o]
        self.gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> tuple:
        """
        Single timestep LSTM computation.

        Args:
            x: (batch, input_size)
            h_prev: (batch, hidden_size)
            c_prev: (batch, hidden_size)

        Returns:
            h_next: (batch, hidden_size)
            c_next: (batch, hidden_size)
        """
        # Concatenate input and previous hidden
        combined = torch.cat([h_prev, x], dim=-1)  # (batch, input_size + hidden_size)

        # Compute all gates at once
        gate_values = self.gates(combined)  # (batch, 4 * hidden_size)

        # Split into individual gates
        f, i, g, o = gate_values.chunk(4, dim=-1)

        f = torch.sigmoid(f)  # forget gate
        i = torch.sigmoid(i)  # input gate
        g = torch.tanh(g)     # candidate
        o = torch.sigmoid(o)  # output gate

        # Update cell and hidden state
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


# ============================================================================
# Section 2: Encoder (processes input sequence)
# ============================================================================

class PointerEncoder(nn.Module):
    """
    LSTM encoder that processes the input sequence and returns all hidden states.

    Processes input left-to-right, one timestep at a time.

    Args:
        input_dim: Dimension of each input element.
        hidden_dim: LSTM hidden dimension.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm_cell = LSTMCellScratch(input_dim, hidden_dim)

    def forward(self, inputs: torch.Tensor) -> tuple:
        """
        Encode the full input sequence.

        Args:
            inputs: (batch, seq_len, input_dim)

        Returns:
            encoder_outputs: (batch, seq_len, hidden_dim) - all hidden states
            h_final: (batch, hidden_dim) - final hidden state
            c_final: (batch, hidden_dim) - final cell state
        """
        batch_size, seq_len, _ = inputs.shape
        device = inputs.device

        # Initialize hidden and cell states
        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        c = torch.zeros(batch_size, self.hidden_dim, device=device)

        outputs = []
        for t in range(seq_len):
            x_t = inputs[:, t, :]  # (batch, input_dim)
            h, c = self.lstm_cell(x_t, h, c)
            outputs.append(h)

        # Stack all hidden states: (batch, seq_len, hidden_dim)
        encoder_outputs = torch.stack(outputs, dim=1)

        return encoder_outputs, h, c


# ============================================================================
# Section 3: Attention Pointer Mechanism
# ============================================================================

class PointerAttention(nn.Module):
    """
    Attention mechanism that produces pointer scores over encoder outputs.

    Implements Bahdanau (additive) attention:
        energy_i = v^T * tanh(W1 * encoder_i + W2 * decoder_state)
        pointer_dist = softmax(energy)

    The attention scores ARE the output -- they point to input positions.

    Args:
        hidden_dim: Dimension of both encoder and decoder hidden states.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)  # encoder projection
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)  # decoder projection
        self.v = nn.Linear(hidden_dim, 1, bias=False)            # score projection

    def forward(
        self,
        encoder_outputs: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute pointer scores over input positions.

        Args:
            encoder_outputs: (batch, seq_len, hidden_dim)
            decoder_hidden: (batch, hidden_dim)

        Returns:
            scores: (batch, seq_len) - raw logits (not softmaxed)
        """
        # Project encoder outputs: (batch, seq_len, hidden_dim)
        enc_proj = self.W1(encoder_outputs)

        # Project decoder hidden: (batch, 1, hidden_dim)
        dec_proj = self.W2(decoder_hidden).unsqueeze(1)

        # Additive attention energy: (batch, seq_len, hidden_dim)
        energy = torch.tanh(enc_proj + dec_proj)

        # Scalar score per position: (batch, seq_len)
        scores = self.v(energy).squeeze(-1)

        return scores


# ============================================================================
# Section 4: Decoder with Pointer
# ============================================================================

class PointerDecoder(nn.Module):
    """
    LSTM decoder that uses attention as a pointer to select input positions.

    At each step:
    1. LSTM takes previous pointed-to input as input
    2. Compute attention over all encoder outputs
    3. Attention scores = pointer distribution over input positions

    Args:
        input_dim: Dimension of input elements.
        hidden_dim: LSTM hidden dimension.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm_cell = LSTMCellScratch(input_dim, hidden_dim)
        self.attention = PointerAttention(hidden_dim)

    def forward(
        self,
        encoder_outputs: torch.Tensor,
        inputs: torch.Tensor,
        h_init: torch.Tensor,
        c_init: torch.Tensor,
        targets: torch.Tensor = None,
        max_steps: int = None,
    ) -> torch.Tensor:
        """
        Decode step-by-step, producing pointer logits at each step.

        Args:
            encoder_outputs: (batch, seq_len, hidden_dim)
            inputs: (batch, seq_len, input_dim) - original inputs for gathering
            h_init: (batch, hidden_dim) - initial hidden state from encoder
            c_init: (batch, hidden_dim) - initial cell state from encoder
            targets: (batch, seq_len) - target indices for teacher forcing (optional)
            max_steps: Number of decode steps

        Returns:
            all_logits: (batch, max_steps, seq_len) - pointer logits
        """
        batch_size, seq_len, input_dim = inputs.shape
        if max_steps is None:
            max_steps = seq_len

        device = inputs.device
        h, c = h_init, c_init

        # First decoder input is zeros (start token)
        decoder_input = torch.zeros(batch_size, input_dim, device=device)

        all_logits = []

        for step in range(max_steps):
            # LSTM step
            h, c = self.lstm_cell(decoder_input, h, c)

            # Compute pointer scores
            scores = self.attention(encoder_outputs, h)  # (batch, seq_len)
            all_logits.append(scores)

            # Determine next decoder input
            if targets is not None and step < max_steps - 1:
                # Teacher forcing: use target index
                idx = targets[:, step]  # (batch,)
                # Gather the pointed-to input element
                idx_expanded = idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, input_dim)
                decoder_input = torch.gather(inputs, 1, idx_expanded).squeeze(1)
            else:
                # Greedy: use argmax
                ptr = scores.argmax(dim=-1)  # (batch,)
                idx_expanded = ptr.unsqueeze(1).unsqueeze(2).expand(-1, 1, input_dim)
                decoder_input = torch.gather(inputs, 1, idx_expanded).squeeze(1)

        # Stack: (batch, max_steps, seq_len)
        return torch.stack(all_logits, dim=1)


# ============================================================================
# Section 5: Full Pointer Network (from scratch)
# ============================================================================

class PointerNetworkScratch(nn.Module):
    """
    Complete Pointer Network assembled from scratch components.

    Architecture:
        1. Encoder LSTM reads input sequence
        2. Decoder LSTM + Pointer Attention outputs position indices

    Args:
        input_dim: Dimension of each input element.
        hidden_dim: Hidden state dimension for both encoder and decoder.
    """

    def __init__(self, input_dim: int = 1, hidden_dim: int = 128):
        super().__init__()
        self.encoder = PointerEncoder(input_dim, hidden_dim)
        self.decoder = PointerDecoder(input_dim, hidden_dim)

    def forward(self, inputs, targets=None, max_steps=None):
        """
        Full forward pass.

        Args:
            inputs: (batch, seq_len, input_dim)
            targets: (batch, seq_len) optional teacher forcing targets
            max_steps: decode steps (defaults to seq_len)

        Returns:
            logits: (batch, max_steps, seq_len)
        """
        encoder_outputs, h_final, c_final = self.encoder(inputs)
        logits = self.decoder(
            encoder_outputs, inputs, h_final, c_final,
            targets=targets, max_steps=max_steps,
        )
        return logits

    def greedy_decode(self, inputs):
        """Greedy decoding without teacher forcing."""
        logits = self.forward(inputs, targets=None)
        return logits.argmax(dim=-1)


# ============================================================================
# Section 6: Data Generation
# ============================================================================

def generate_sorting_data(n_samples=5000, seq_len=10, seed=42):
    """
    Generate sorting task: input random numbers, target = sorting indices.

    Returns:
        inputs: (n_samples, seq_len, 1)
        targets: (n_samples, seq_len)
    """
    set_seed(seed)
    values = torch.rand(n_samples, seq_len)
    targets = values.argsort(dim=-1)
    inputs = values.unsqueeze(-1)
    return inputs, targets


# ============================================================================
# Section 7: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify the from-scratch Pointer Network implementation:
    1. Check encoder output shapes
    2. Check attention score shapes
    3. Check full model output shapes
    4. Test overfit on a tiny dataset
    """
    print("=" * 60)
    print("VERIFICATION: Pointer Network (from scratch)")
    print("=" * 60)

    set_seed(42)
    device = get_device()

    batch_size = 4
    seq_len = 6
    input_dim = 1
    hidden_dim = 64

    # Test 1: Encoder shapes
    print("\n[Test 1] Encoder output shapes...")
    encoder = PointerEncoder(input_dim, hidden_dim).to(device)
    x = torch.randn(batch_size, seq_len, input_dim, device=device)
    enc_out, h_final, c_final = encoder(x)

    assert enc_out.shape == (batch_size, seq_len, hidden_dim), \
        f"Expected ({batch_size}, {seq_len}, {hidden_dim}), got {enc_out.shape}"
    assert h_final.shape == (batch_size, hidden_dim)
    assert c_final.shape == (batch_size, hidden_dim)
    print(f"  Encoder output: {tuple(enc_out.shape)}  PASS")
    print(f"  Final hidden: {tuple(h_final.shape)}  PASS")

    # Test 2: Attention shapes
    print("\n[Test 2] Attention scores shape...")
    attention = PointerAttention(hidden_dim).to(device)
    scores = attention(enc_out, h_final)
    assert scores.shape == (batch_size, seq_len), \
        f"Expected ({batch_size}, {seq_len}), got {scores.shape}"
    print(f"  Attention scores: {tuple(scores.shape)}  PASS")

    # Test 3: Full model shapes
    print("\n[Test 3] Full model output shapes...")
    model = PointerNetworkScratch(input_dim=1, hidden_dim=hidden_dim).to(device)
    targets = torch.randint(0, seq_len, (batch_size, seq_len), device=device)
    logits = model(x, targets=targets)
    assert logits.shape == (batch_size, seq_len, seq_len), \
        f"Expected ({batch_size}, {seq_len}, {seq_len}), got {logits.shape}"
    print(f"  Model output (logits): {tuple(logits.shape)}  PASS")

    decoded = model.greedy_decode(x)
    assert decoded.shape == (batch_size, seq_len)
    print(f"  Greedy decode: {tuple(decoded.shape)}  PASS")

    # Test 4: Overfit on tiny sorting task
    print("\n[Test 4] Overfit on tiny sorting dataset...")
    n_tiny = 32
    values = torch.rand(n_tiny, seq_len)
    true_order = values.argsort(dim=-1)
    tiny_inputs = values.unsqueeze(-1).to(device)
    tiny_targets = true_order.to(device)

    model = PointerNetworkScratch(input_dim=1, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(300):
        logits = model(tiny_inputs, targets=tiny_targets)
        loss = criterion(
            logits.reshape(-1, seq_len),
            tiny_targets.reshape(-1),
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                preds = model.greedy_decode(tiny_inputs)
                seq_acc = (preds == tiny_targets).all(dim=-1).float().mean().item()
            print(f"    Epoch {epoch+1}: loss={loss.item():.4f}, seq_acc={seq_acc:.4f}")
            model.train()

    model.eval()
    with torch.no_grad():
        preds = model.greedy_decode(tiny_inputs)
        final_acc = (preds == tiny_targets).all(dim=-1).float().mean().item()
        elem_acc = (preds == tiny_targets).float().mean().item()

    assert elem_acc > 0.7, f"Expected >70% element accuracy on overfit, got {elem_acc:.4f}"
    print(f"  Final element accuracy: {elem_acc:.4f}  PASS")
    print(f"  Final sequence accuracy: {final_acc:.4f}")

    print("\n" + "=" * 60)
    print("ALL VERIFICATION TESTS PASSED")
    print("=" * 60)


# ============================================================================
# Section 8: Main Demo
# ============================================================================

def main():
    """
    Train a from-scratch Pointer Network on the sorting task.
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    seq_len = 8
    print(f"\nTask: Sort sequences of {seq_len} random numbers using pointer mechanism")
    print("Output at each step is a position index into the input\n")

    # Data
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

    # Model
    model = PointerNetworkScratch(input_dim=1, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    print("\n--- Training ---")
    for epoch in range(40):
        model.train()
        total_loss = 0.0
        for batch_inputs, batch_targets in train_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)

            logits = model(batch_inputs, targets=batch_targets)
            loss = criterion(
                logits.reshape(-1, seq_len),
                batch_targets.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for vi, vt in val_loader:
                    vi, vt = vi.to(device), vt.to(device)
                    preds = model.greedy_decode(vi)
                    correct += (preds == vt).all(dim=-1).sum().item()
                    total += vt.size(0)
            val_acc = correct / total
            print(
                f"  Epoch {epoch+1:3d} | Loss: {total_loss/len(train_loader):.4f} | "
                f"Val Seq Acc: {val_acc:.4f}"
            )

    # Show samples
    print("\n--- Sample Predictions ---")
    model.eval()
    with torch.no_grad():
        sample_in = inputs[n_train:n_train+5].to(device)
        sample_tgt = targets[n_train:n_train+5]
        sample_pred = model.greedy_decode(sample_in).cpu()

    for i in range(5):
        vals = sample_in[i, :, 0].cpu().tolist()
        pred = sample_pred[i].tolist()
        true = sample_tgt[i].tolist()
        match = "CORRECT" if pred == true else "WRONG"
        print(f"  Values: [{', '.join(f'{v:.2f}' for v in vals)}]")
        print(f"  Pred indices: {pred}")
        print(f"  True indices: {true}  [{match}]")
        print()


if __name__ == "__main__":
    verify_equivalence()
    print("\n\n")
    main()
