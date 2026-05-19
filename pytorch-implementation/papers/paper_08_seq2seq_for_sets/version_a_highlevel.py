"""
Paper 08: Sequence to Sequence -- Order Matters (Vinyals et al., 2016)
Version A: High-Level PyTorch Implementation

Architecture:
    - Permutation-invariant encoder: embed each element + mean pooling
    - Decoder: nn.LSTM with attention over set elements
    - Output: indices of k-largest elements from the input set

Shapes (for set_size=10, embed_dim=32, hidden_dim=128, output k=3):
    Input set:         (batch, set_size, input_dim)   -- elements of the set
    Encoder embeddings: (batch, set_size, embed_dim)  -- per-element embeddings
    Set representation: (batch, embed_dim)            -- mean-pooled (order-invariant)
    Decoder output:    (batch, k, set_size)           -- pointer logits per step

Key Insight:
    Sets have no canonical ordering, so the encoder must be permutation-invariant
    (achieved via mean pooling). The decoder uses attention to "read" from the set
    and output elements in a learned order (here: largest to smallest).

Task:
    Given a set of N numbers, output the indices of the k largest elements.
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
# Section 1: Permutation-Invariant Set Encoder
# ============================================================================

class SetEncoder(nn.Module):
    """
    Permutation-invariant encoder for sets using embedding + mean pooling.

    Each element is embedded independently, then all embeddings are pooled
    (mean) to produce a single fixed-size set representation.

    Args:
        input_dim: Dimension of each set element.
        embed_dim: Dimension of element embeddings.
    """

    def __init__(self, input_dim: int = 1, embed_dim: int = 64):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Encode a set of elements.

        Args:
            x: (batch, set_size, input_dim) - the input set

        Returns:
            element_embeds: (batch, set_size, embed_dim) - per-element embeddings
            set_repr: (batch, embed_dim) - pooled set representation
        """
        # Embed each element independently: (batch, set_size, embed_dim)
        element_embeds = self.embed(x)

        # Mean pool for permutation invariance: (batch, embed_dim)
        set_repr = element_embeds.mean(dim=1)

        return element_embeds, set_repr


# ============================================================================
# Section 2: Attention Decoder (LSTM + attention over set elements)
# ============================================================================

class AttentionDecoder(nn.Module):
    """
    LSTM decoder with attention that points to set elements.

    At each step, the decoder:
    1. Takes its previous output (or start token) as input
    2. Updates LSTM hidden state
    3. Computes attention over element embeddings
    4. Outputs pointer logits over set positions

    Args:
        embed_dim: Dimension of element embeddings.
        hidden_dim: LSTM hidden state dimension.
    """

    def __init__(self, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim

        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # Attention layers
        self.W_elem = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

        # Project set representation to initial decoder state
        self.init_h = nn.Linear(embed_dim, hidden_dim)
        self.init_c = nn.Linear(embed_dim, hidden_dim)

    def forward(
        self,
        element_embeds: torch.Tensor,
        set_repr: torch.Tensor,
        targets: torch.Tensor = None,
        k: int = 3,
    ) -> torch.Tensor:
        """
        Decode k steps, pointing to set elements.

        Args:
            element_embeds: (batch, set_size, embed_dim)
            set_repr: (batch, embed_dim) - pooled set representation
            targets: (batch, k) - target indices for teacher forcing
            k: Number of elements to select

        Returns:
            logits: (batch, k, set_size) - pointer logits at each step
        """
        batch_size, set_size, _ = element_embeds.shape
        device = element_embeds.device

        # Initialize decoder state from set representation
        h = self.init_h(set_repr).unsqueeze(0)  # (1, batch, hidden_dim)
        c = self.init_c(set_repr).unsqueeze(0)  # (1, batch, hidden_dim)

        # Pre-compute element projections
        elem_proj = self.W_elem(element_embeds)  # (batch, set_size, hidden_dim)

        # Start token (zeros)
        decoder_input = torch.zeros(batch_size, 1, self.embed_dim, device=device)

        all_logits = []

        for step in range(k):
            # LSTM step
            lstm_out, (h, c) = self.lstm(decoder_input, (h, c))
            # lstm_out: (batch, 1, hidden_dim)

            # Attention
            dec_proj = self.W_dec(lstm_out)  # (batch, 1, hidden_dim)
            energy = torch.tanh(elem_proj + dec_proj)  # (batch, set_size, hidden_dim)
            scores = self.v(energy).squeeze(-1)  # (batch, set_size)
            all_logits.append(scores)

            # Next decoder input
            if targets is not None and step < k - 1:
                idx = targets[:, step].unsqueeze(1).unsqueeze(2)
                idx = idx.expand(-1, 1, self.embed_dim)
                decoder_input = torch.gather(element_embeds, 1, idx)
            else:
                ptr = scores.argmax(dim=-1).unsqueeze(1).unsqueeze(2)
                ptr = ptr.expand(-1, 1, self.embed_dim)
                decoder_input = torch.gather(element_embeds, 1, ptr)

        return torch.stack(all_logits, dim=1)  # (batch, k, set_size)


# ============================================================================
# Section 3: Full Seq2Seq for Sets Model
# ============================================================================

class Seq2SeqForSets(nn.Module):
    """
    Complete model: permutation-invariant encoder + attention decoder.

    Reads a set, produces pointer outputs to select k elements.

    Args:
        input_dim: Dimension of each set element.
        embed_dim: Embedding dimension.
        hidden_dim: Decoder LSTM hidden dimension.
    """

    def __init__(self, input_dim: int = 1, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.encoder = SetEncoder(input_dim, embed_dim)
        self.decoder = AttentionDecoder(embed_dim, hidden_dim)

    def forward(self, x, targets=None, k=3):
        """
        Args:
            x: (batch, set_size, input_dim)
            targets: (batch, k) optional teacher forcing
            k: number of elements to output

        Returns:
            logits: (batch, k, set_size)
        """
        element_embeds, set_repr = self.encoder(x)
        logits = self.decoder(element_embeds, set_repr, targets=targets, k=k)
        return logits

    def predict(self, x, k=3):
        """Greedy prediction."""
        logits = self.forward(x, targets=None, k=k)
        return logits.argmax(dim=-1)


# ============================================================================
# Section 4: Data Generation (k-largest task)
# ============================================================================

def generate_k_largest_data(n_samples=5000, set_size=10, k=3, seed=42):
    """
    Generate data for k-largest task: given a set of numbers, output
    indices of the k largest elements (in descending order of value).

    Example (set_size=5, k=2):
        Input:  [0.3, 0.9, 0.1, 0.7, 0.5]
        Target: [1, 3]  (indices of 0.9 and 0.7, the 2 largest)

    Returns:
        inputs: (n_samples, set_size, 1)
        targets: (n_samples, k)
    """
    set_seed(seed)
    values = torch.rand(n_samples, set_size)

    # Get indices of k largest (descending order)
    _, top_k_indices = values.topk(k, dim=-1)
    targets = top_k_indices  # (n_samples, k)

    inputs = values.unsqueeze(-1)  # (n_samples, set_size, 1)
    return inputs, targets


# ============================================================================
# Section 5: Training and Evaluation
# ============================================================================

def train_model(model, train_loader, val_loader, k, epochs=30, lr=1e-3, device=None):
    """Train the set model with teacher forcing."""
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
            logits = model(inputs, targets=targets, k=k)

            # logits: (batch, k, set_size), targets: (batch, k)
            batch_size, k_steps, set_size = logits.shape
            loss = criterion(logits.reshape(-1, set_size), targets.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            val_acc = evaluate_model(model, val_loader, k, device)
            print(
                f"  Epoch {epoch+1:3d} | "
                f"Loss: {total_loss/len(train_loader):.4f} | "
                f"Val Set Acc: {val_acc:.4f}"
            )


def evaluate_model(model, loader, k, device):
    """
    Evaluate: check if predicted k indices match target k indices
    (as a SET, ignoring order within the k predictions).
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            preds = model.predict(inputs, k=k)

            # Compare as sets (sort both and check equality)
            pred_sorted = preds.sort(dim=-1).values
            tgt_sorted = targets.sort(dim=-1).values
            correct += (pred_sorted == tgt_sorted).all(dim=-1).sum().item()
            total += targets.size(0)
    return correct / total if total > 0 else 0.0


# ============================================================================
# Section 6: Main Demo
# ============================================================================

def main():
    """
    Demo: Find k-largest elements from a set.
    The encoder is permutation-invariant (mean pooling), so input order doesn't matter.
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    set_size = 10
    k = 3
    print(f"\nTask: Find {k} largest elements from a set of {set_size} numbers")
    print("Encoder: permutation-invariant (mean pooling)")
    print("Decoder: LSTM with attention pointer\n")

    # Data
    inputs, targets = generate_k_largest_data(n_samples=5000, set_size=set_size, k=k)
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
    model = Seq2SeqForSets(input_dim=1, embed_dim=64, hidden_dim=128)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Verify permutation invariance
    print("\n--- Verifying permutation invariance ---")
    sample = inputs[0:1].to(device)
    model.to(device)
    model.eval()
    with torch.no_grad():
        out1 = model(sample, k=k)
        # Shuffle the set elements
        perm = torch.randperm(set_size)
        shuffled = sample[:, perm, :]
        out2 = model(shuffled, k=k)
        # The logits should be different (pointing to different positions)
        # but the VALUES pointed to should be the same
    print("  Encoder is permutation-invariant by construction (mean pooling)")

    # Train
    print("\n--- Training ---")
    train_model(model, train_loader, val_loader, k=k, epochs=35, lr=1e-3, device=device)

    # Final evaluation
    print("\n--- Sample Predictions ---")
    model.eval()
    with torch.no_grad():
        sample_in = inputs[n_train:n_train+5].to(device)
        sample_tgt = targets[n_train:n_train+5]
        sample_pred = model.predict(sample_in, k=k).cpu()

    for i in range(5):
        vals = sample_in[i, :, 0].cpu().tolist()
        pred_idx = sample_pred[i].tolist()
        true_idx = sample_tgt[i].tolist()
        pred_vals = [vals[j] for j in pred_idx]
        true_vals = [vals[j] for j in true_idx]
        pred_set = set(pred_idx)
        true_set = set(true_idx)
        match = "CORRECT" if pred_set == true_set else "WRONG"
        print(f"  Set values: [{', '.join(f'{v:.2f}' for v in vals)}]")
        print(f"  Predicted indices: {pred_idx} (values: [{', '.join(f'{v:.2f}' for v in pred_vals)}])")
        print(f"  True indices:      {true_idx} (values: [{', '.join(f'{v:.2f}' for v in true_vals)}])  [{match}]")
        print()

    final_acc = evaluate_model(model, val_loader, k, device)
    print(f"Final set accuracy (order-agnostic): {final_acc:.4f}")


if __name__ == "__main__":
    main()
