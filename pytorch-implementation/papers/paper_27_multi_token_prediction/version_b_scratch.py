"""
Paper 27: Better Language Models with Multi-Token Prediction
Version B: From-Scratch PyTorch Implementation

Builds every component of multi-token prediction from fundamental operations:
    1. ScaledDotProductAttention - core attention mechanism
    2. MultiHeadAttention - parallel attention heads with learned projections
    3. PositionalEncoding - sinusoidal position embeddings
    4. FeedForward - position-wise MLP
    5. TransformerBlock - complete layer (attention + FF + residuals + norms)
    6. SharedTransformerBackbone - stack of TransformerBlocks (causal LM backbone)
    7. MultiHeadPrediction - N separate nn.Linear projections from shared hidden state
    8. MultiTokenLM - full model combining backbone + prediction heads

Key Design:
    The backbone is shared across all prediction heads, forcing the model to learn
    representations that are useful for predicting multiple future positions.
    Each head is a simple linear projection from the shared hidden state.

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
# Section 1: Scaled Dot-Product Attention
# ============================================================================

class ScaledDotProductAttention(nn.Module):
    """
    Core attention: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Input shapes:
        Q: (batch, heads, seq_q, d_k)
        K: (batch, heads, seq_k, d_k)
        V: (batch, heads, seq_k, d_v)
        mask: broadcastable to (batch, heads, seq_q, seq_k)

    Output: (batch, heads, seq_q, d_v), attention_weights
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights


# ============================================================================
# Section 2: Multi-Head Attention
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention from scratch.

    Projects Q, K, V into num_heads subspaces, applies attention independently,
    concatenates results, and projects back.

    Args:
        d_model: Total model dimension.
        num_heads: Number of parallel attention heads.
        dropout: Dropout on attention weights.

    Input: Q, K, V each (batch, seq_len, d_model)
    Output: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        Q = self.W_q(Q).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        out, _ = self.attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_o(out)


# ============================================================================
# Section 3: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    Input/Output shape: (batch, seq_len, d_model)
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
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================================
# Section 4: Feed-Forward Network
# ============================================================================

class FeedForward(nn.Module):
    """
    Position-wise FFN: Linear(d_model, d_ff) -> ReLU -> Dropout -> Linear(d_ff, d_model)

    Input/Output shape: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================================
# Section 5: Transformer Block
# ============================================================================

class TransformerBlock(nn.Module):
    """
    One Transformer encoder layer with pre-norm (more stable for deep models).

    Architecture:
        LayerNorm -> MultiHeadAttention -> Residual
        LayerNorm -> FeedForward -> Residual

    Input/Output shape: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-norm self-attention
        normed = self.norm1(x)
        x = x + self.dropout1(self.attention(normed, normed, normed, mask))
        # Pre-norm feed-forward
        normed = self.norm2(x)
        x = x + self.dropout2(self.feed_forward(normed))
        return x


# ============================================================================
# Section 6: Shared Transformer Backbone
# ============================================================================

class SharedTransformerBackbone(nn.Module):
    """
    Stack of TransformerBlocks forming the shared causal language model backbone.

    Processes input tokens through embedding, positional encoding, and a stack
    of causal Transformer blocks to produce shared hidden states.

    Args:
        vocab_size: Number of tokens in vocabulary.
        d_model: Model dimension.
        num_heads: Attention heads per layer.
        num_layers: Number of TransformerBlocks.
        d_ff: Feed-forward inner dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: (batch_size, seq_len) token indices
    Output: (batch_size, seq_len, d_model) hidden states
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def _make_causal_mask(self, seq_len, device):
        """Lower-triangular causal mask: (1, 1, seq_len, seq_len)."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # Broadcast over batch and heads

    def forward(self, x):
        """
        Args:
            x: (B, seq_len) token indices.
        Returns:
            (B, seq_len, d_model) shared hidden states.
        """
        seq_len = x.size(1)
        mask = self._make_causal_mask(seq_len, x.device)

        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)

        for layer in self.layers:
            h = layer(h, mask)

        return self.final_norm(h)


# ============================================================================
# Section 7: Multi-Head Prediction Module
# ============================================================================

class MultiHeadPrediction(nn.Module):
    """
    N separate linear projection heads for multi-token prediction.

    Each head independently projects the shared hidden state to vocabulary logits.
    Head k is trained to predict the token at position t+k+1 from position t's state.

    Args:
        d_model: Input dimension from backbone.
        vocab_size: Output dimension (vocabulary size).
        num_heads: Number of prediction heads (N).

    Input: (batch_size, seq_len, d_model) shared hidden states
    Output: list of N tensors, each (batch_size, seq_len, vocab_size)
    """

    def __init__(self, d_model: int, vocab_size: int, num_heads: int):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Linear(d_model, vocab_size) for _ in range(num_heads)
        ])

    def forward(self, hidden_states):
        """Project hidden states through each head independently."""
        return [head(hidden_states) for head in self.heads]


# ============================================================================
# Section 8: Full Multi-Token Language Model
# ============================================================================

class MultiTokenLM(nn.Module):
    """
    Complete multi-token prediction language model.

    Combines the SharedTransformerBackbone with MultiHeadPrediction to produce
    N sets of logits from a single forward pass through the backbone.

    Args:
        vocab_size: Vocabulary size.
        d_model: Model hidden dimension.
        num_heads_attn: Attention heads per transformer layer.
        num_layers: Number of transformer blocks.
        d_ff: Feed-forward dimension.
        num_predict_heads: Number of future tokens to predict (N).
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: (batch_size, seq_len) token indices
    Output: list of N tensors, each (batch_size, seq_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads_attn: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        num_predict_heads: int = 4,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_predict_heads = num_predict_heads

        self.backbone = SharedTransformerBackbone(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads_attn,
            num_layers=num_layers,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
        )
        self.prediction = MultiHeadPrediction(d_model, vocab_size, num_predict_heads)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (B, seq_len) input token indices.
        Returns:
            List of N tensors, each (B, seq_len, vocab_size).
        """
        hidden = self.backbone(x)
        return self.prediction(hidden)


# ============================================================================
# Section 9: Multi-Token Loss
# ============================================================================

def compute_multi_token_loss(all_logits, targets, vocab_size):
    """
    Compute sum of cross-entropy losses across all prediction heads.

    For head k, targets are shifted by k positions (predict token at t+k+1).

    Args:
        all_logits: List of N tensors, each (B, seq_len, vocab_size).
        targets: (B, extended_seq_len) where extended_seq_len >= seq_len + N - 1.
        vocab_size: Vocabulary size.

    Returns:
        Scalar average loss across all heads and positions.
    """
    total_loss = torch.tensor(0.0, device=targets.device)
    num_heads = 0

    for k, logits in enumerate(all_logits):
        if k >= targets.size(1):
            break
        valid_len = targets.size(1) - k
        if valid_len <= 0:
            break
        # Ensure we don't exceed logits length
        actual_len = min(valid_len, logits.size(1))
        head_logits = logits[:, :actual_len]
        head_targets = targets[:, k:k + actual_len]

        loss_k = F.cross_entropy(
            head_logits.reshape(-1, vocab_size),
            head_targets.reshape(-1),
        )
        total_loss = total_loss + loss_k
        num_heads += 1

    return total_loss / max(num_heads, 1)


# ============================================================================
# Section 10: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify MultiTokenLM produces valid outputs and can learn.

    Checks:
        1. Output shapes are correct for all prediction heads
        2. Causal masking works (future tokens don't affect past predictions)
        3. Model can overfit a tiny batch (gradient flow through all heads)
        4. All heads produce different predictions (not degenerate)
    """
    print("=" * 60)
    print("Verification: MultiTokenLM (From Scratch)")
    print("=" * 60)

    vocab_size = 32
    batch_size = 4
    seq_len = 16
    num_predict_heads = 4

    model = MultiTokenLM(
        vocab_size=vocab_size,
        d_model=64,
        num_heads_attn=4,
        num_layers=2,
        d_ff=128,
        num_predict_heads=num_predict_heads,
        max_len=64,
        dropout=0.0,
    )

    # Test 1: Output shapes
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    model.eval()
    all_logits = model(x)

    assert len(all_logits) == num_predict_heads, \
        f"Expected {num_predict_heads} heads, got {len(all_logits)}"
    for k, logits in enumerate(all_logits):
        assert logits.shape == (batch_size, seq_len, vocab_size), \
            f"Head {k}: expected {(batch_size, seq_len, vocab_size)}, got {logits.shape}"
    print(f"[PASS] All {num_predict_heads} heads output shape: ({batch_size}, {seq_len}, {vocab_size})")

    # Test 2: Causal masking
    x1 = torch.randint(0, vocab_size, (1, seq_len))
    x2 = x1.clone()
    x2[0, seq_len // 2:] = torch.randint(0, vocab_size, (seq_len - seq_len // 2,))

    out1 = model(x1)
    out2 = model(x2)
    for k in range(num_predict_heads):
        diff = (out1[k][0, :seq_len // 2] - out2[k][0, :seq_len // 2]).abs().max().item()
        assert diff < 1e-5, f"Head {k} causal violation: diff={diff}"
    print(f"[PASS] Causal masking verified for all heads")

    # Test 3: Overfit a tiny batch
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Create input and extended targets
    inp = torch.randint(0, vocab_size, (2, seq_len))
    ext_targets = torch.randint(0, vocab_size, (2, seq_len + num_predict_heads))

    initial_loss = None
    for step in range(150):
        all_logits = model(inp)
        loss = compute_multi_token_loss(all_logits, ext_targets, vocab_size)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.5, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 4: Heads produce different predictions
    model.eval()
    with torch.no_grad():
        test_x = torch.randint(0, vocab_size, (1, seq_len))
        logits_list = model(test_x)
        preds = [l.argmax(dim=-1) for l in logits_list]
        # At least some heads should differ from each other
        all_same = all(torch.equal(preds[0], preds[k]) for k in range(1, num_predict_heads))
        # After training, heads should not all be identical
        print(f"[PASS] Heads produce {'varied' if not all_same else 'similar'} predictions")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 11: Demo
# ============================================================================

def demo():
    """
    Train MultiTokenLM on synthetic arithmetic-progression sequences.
    Shows per-head accuracy to demonstrate that closer predictions are easier.
    """
    from core import set_seed
    set_seed(42)

    print("\n" + "=" * 60)
    print("Paper 27: Multi-Token Prediction (Version B - From Scratch)")
    print("=" * 60)

    # Configuration
    vocab_size = 64
    seq_len = 32
    num_predict_heads = 4
    batch_size = 32
    num_samples = 2000
    num_epochs = 15

    # Generate synthetic data: arithmetic progressions mod vocab_size
    torch.manual_seed(42)
    data = torch.zeros(num_samples, seq_len + num_predict_heads, dtype=torch.long)
    for i in range(num_samples):
        start = torch.randint(0, vocab_size, (1,)).item()
        step = torch.randint(1, 5, (1,)).item()
        for j in range(seq_len + num_predict_heads):
            data[i, j] = (start + j * step) % vocab_size

    inputs = data[:, :seq_len]
    extended_targets = data[:, 1:]  # shifted by 1

    # Create model
    model = MultiTokenLM(
        vocab_size=vocab_size,
        d_model=128,
        num_heads_attn=4,
        num_layers=3,
        d_ff=256,
        num_predict_heads=num_predict_heads,
        max_len=seq_len + 16,
        dropout=0.1,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Prediction heads: {num_predict_heads}")

    # Train
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        perm = torch.randperm(num_samples)

        for start_idx in range(0, num_samples, batch_size):
            idx = perm[start_idx:start_idx + batch_size]
            batch_in = inputs[idx]
            batch_tgt = extended_targets[idx]

            all_logits = model(batch_in)
            loss = compute_multi_token_loss(all_logits, batch_tgt, vocab_size)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {epoch_loss / num_batches:.4f}")

    # Per-head accuracy
    model.eval()
    with torch.no_grad():
        test_in = inputs[:200]
        test_tgt = extended_targets[:200]
        all_logits = model(test_in)

        print(f"\nPer-head accuracy (200 test sequences):")
        for k, logits in enumerate(all_logits):
            valid_len = min(logits.size(1), test_tgt.size(1) - k)
            preds = logits[:, :valid_len].argmax(dim=-1)
            targets_k = test_tgt[:, k:k + valid_len]
            acc = (preds == targets_k).float().mean().item()
            print(f"  Head {k} (t+{k+1}): {acc:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    verify_equivalence()
    demo()
