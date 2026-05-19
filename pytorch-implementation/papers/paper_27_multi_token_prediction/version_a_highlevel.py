"""
Paper 27: Better Language Models with Multi-Token Prediction
Version A: High-Level PyTorch Implementation

Implements a Transformer language model with multiple output heads, each
predicting the token at position +1, +2, ... +N simultaneously. The loss
is the average cross-entropy across all N prediction heads.

Architecture:
    Token Embedding -> Positional Encoding -> N x TransformerEncoderLayer (causal)
    -> Shared hidden states -> N separate Linear heads -> N sets of logits

Key Insight:
    Multi-token prediction encourages the model to plan ahead and learn richer
    internal representations, since it must simultaneously predict multiple
    future tokens from the same hidden state.

Input shape:  (batch_size, seq_len) token indices
Output shape: list of N tensors, each (batch_size, seq_len, vocab_size)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Section 1: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input shape:  (batch_size, seq_len, d_model)
    Output shape: (batch_size, seq_len, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================================
# Section 2: Multi-Token Prediction Transformer LM
# ============================================================================

class MultiTokenPredictionLM(nn.Module):
    """
    Transformer LM with N prediction heads for multi-token prediction.

    The shared backbone processes the input sequence and produces hidden states.
    Then N separate linear heads each predict a different future token offset.

    Head k predicts the token at position (t + k + 1) from hidden state at position t.

    Args:
        vocab_size: Number of tokens in vocabulary.
        d_model: Model hidden dimension.
        num_heads: Number of attention heads per layer.
        num_layers: Number of Transformer encoder layers.
        d_ff: Feed-forward inner dimension.
        num_predict_heads: Number of future tokens to predict (N).
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input:  (batch_size, seq_len) token indices
    Output: list of N tensors, each (batch_size, seq_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        num_predict_heads: int = 4,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_predict_heads = num_predict_heads
        self.vocab_size = vocab_size

        # Shared backbone
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # N separate prediction heads
        self.prediction_heads = nn.ModuleList([
            nn.Linear(d_model, vocab_size) for _ in range(num_predict_heads)
        ])

        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Forward pass producing N sets of logits.

        Args:
            x: (B, seq_len) input token indices.

        Returns:
            List of N tensors, each (B, seq_len, vocab_size).
            heads[k] gives logits for predicting token at position t+k+1.
        """
        seq_len = x.size(1)

        # Causal mask: positions can only attend to earlier positions
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)

        # Shared backbone computation
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        h = self.transformer(h, mask=causal_mask, is_causal=True)

        # Each head projects shared hidden states to vocab logits
        all_logits = [head(h) for head in self.prediction_heads]
        return all_logits


# ============================================================================
# Section 3: Multi-Token Loss Computation
# ============================================================================

def multi_token_loss(
    all_logits: list[torch.Tensor],
    targets: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """
    Compute average cross-entropy loss across all prediction heads.

    For head k, the target at position t is the token at position t+k+1.
    We shift the target sequence accordingly for each head.

    Args:
        all_logits: List of N tensors, each (B, seq_len, vocab_size).
        targets: (B, seq_len) ground truth token indices (the full sequence shifted by 1).
        vocab_size: Vocabulary size for reshaping.

    Returns:
        Scalar loss (average over all valid positions and all heads).
    """
    total_loss = torch.tensor(0.0, device=targets.device)
    num_valid_heads = 0

    for k, logits in enumerate(all_logits):
        # Head k predicts position t+k+1 from position t
        # So targets for head k start at position k in the target sequence
        if k >= targets.size(1):
            break

        # Truncate logits and shift targets to match lengths
        target_len = targets.size(1) - k
        logit_len = logits.size(1)
        valid_len = min(target_len, logit_len)
        head_logits = logits[:, :valid_len]  # (B, valid_len, V)
        head_targets = targets[:, k:k + valid_len]  # (B, valid_len)

        loss_k = F.cross_entropy(
            head_logits.reshape(-1, vocab_size),
            head_targets.reshape(-1),
        )
        total_loss = total_loss + loss_k
        num_valid_heads += 1

    return total_loss / max(num_valid_heads, 1)


# ============================================================================
# Section 4: Demo - Training on Synthetic Sequences
# ============================================================================

def demo():
    """
    Demonstrates multi-token prediction on synthetic sequential data.

    Creates sequences with simple patterns (e.g., arithmetic progressions)
    and trains the model to predict multiple future tokens simultaneously.
    """
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Paper 27: Multi-Token Prediction (Version A - High Level)")
    print("=" * 60)

    # Hyperparameters
    vocab_size = 64
    seq_len = 32
    num_predict_heads = 4
    batch_size = 32
    num_samples = 2000
    num_epochs = 15

    # Generate synthetic data: sequences with simple repeating patterns
    # Pattern: token_i = (start + i * step) % vocab_size
    torch.manual_seed(42)
    data = torch.zeros(num_samples, seq_len + num_predict_heads, dtype=torch.long)
    for i in range(num_samples):
        start = torch.randint(0, vocab_size, (1,)).item()
        step = torch.randint(1, 5, (1,)).item()
        for j in range(seq_len + num_predict_heads):
            data[i, j] = (start + j * step) % vocab_size

    # Split into input/target
    inputs = data[:, :seq_len]  # (num_samples, seq_len)
    targets = data[:, 1:seq_len + 1]  # (num_samples, seq_len) - shifted by 1

    # Extended targets for multi-token: we need tokens at +1, +2, ..., +N
    extended_targets = data[:, 1:]  # (num_samples, seq_len + N - 1)

    # Create model
    model = MultiTokenPredictionLM(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=3,
        d_ff=256,
        num_predict_heads=num_predict_heads,
        max_len=seq_len + 16,
        dropout=0.1,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Number of prediction heads: {num_predict_heads}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Sequence length: {seq_len}")

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0

        # Shuffle
        perm = torch.randperm(num_samples)
        inputs_shuffled = inputs[perm]
        targets_shuffled = extended_targets[perm]

        for start_idx in range(0, num_samples, batch_size):
            batch_inputs = inputs_shuffled[start_idx:start_idx + batch_size]
            batch_targets = targets_shuffled[start_idx:start_idx + batch_size]

            all_logits = model(batch_inputs)
            loss = multi_token_loss(all_logits, batch_targets, vocab_size)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {avg_loss:.4f}")

    # Evaluation: check per-head accuracy
    model.eval()
    with torch.no_grad():
        test_inputs = inputs[:100]
        test_targets = extended_targets[:100]
        all_logits = model(test_inputs)

        print(f"\nPer-head accuracy (first 100 sequences):")
        for k, logits in enumerate(all_logits):
            target_len = test_targets.size(1) - k
            logit_len = logits.size(1)
            valid_len = min(target_len, logit_len)
            head_logits = logits[:, :valid_len]
            head_targets = test_targets[:, k:k + valid_len]
            preds = head_logits.argmax(dim=-1)
            acc = (preds == head_targets).float().mean().item()
            print(f"  Head {k} (predict t+{k+1}): accuracy = {acc:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    demo()
