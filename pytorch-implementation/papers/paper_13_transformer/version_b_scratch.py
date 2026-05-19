"""
Paper 13: Attention Is All You Need
Version B: From-Scratch PyTorch Implementation

Builds every Transformer component from fundamental nn.Linear and nn.Module layers,
mirroring the NumPy implementation in 13_attention_is_all_you_need.ipynb.

Each component is a standalone, reusable module:
    1. ScaledDotProductAttention — the core attention operation
    2. MultiHeadAttention — parallel attention with learned projections
    3. PositionalEncoding — sinusoidal position embeddings
    4. FeedForward — position-wise two-layer MLP
    5. TransformerBlock — one complete layer (attention + FF + residuals)
    6. TransformerLMScratch — full decoder-only language model
    7. TransformerSeq2SeqScratch — full encoder-decoder model
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Scaled Dot-Product Attention
# ============================================================================

class ScaledDotProductAttention(nn.Module):
    """
    Core attention mechanism: Attention(Q, K, V) = softmax(QK^T / √d_k) V

    This is the fundamental building block of all attention-based models.
    Computes compatibility between queries and keys, then uses the resulting
    weights to aggregate values.

    Args:
        dropout: Dropout rate on attention weights (default: 0.0).

    Input shapes:
        Q: (batch, heads, seq_len_q, d_k)
        K: (batch, heads, seq_len_k, d_k)
        V: (batch, heads, seq_len_k, d_v)
        mask: (seq_len_q, seq_len_k) or (batch, 1, seq_len_q, seq_len_k)

    Output: (batch, heads, seq_len_q, d_v), attention_weights
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention output and weights.

        The scaling factor √d_k prevents dot products from growing too large,
        which would push softmax into regions with extremely small gradients.
        """
        d_k = Q.size(-1)

        # Compute attention scores: (B, H, Q_len, K_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask (e.g., causal mask to block future positions)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Normalize to get attention weights that sum to 1
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        output = torch.matmul(attn_weights, V)
        return output, attn_weights


# ============================================================================
# Section 2: Multi-Head Attention (from scratch)
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention: run multiple attention operations in parallel.

    Instead of performing a single attention with d_model-dimensional keys/values,
    we project Q, K, V into num_heads separate subspaces of dimension d_k = d_model // num_heads,
    run attention independently in each head, concatenate outputs, and project back.

    This allows the model to jointly attend to information from different
    representation subspaces at different positions.

    Args:
        d_model: Total model dimension.
        num_heads: Number of parallel attention heads.
        dropout: Dropout on attention weights.

    Input shapes:
        Q, K, V: (batch, seq_len, d_model)
        mask: (seq_len, seq_len) or broadcastable

    Output: (batch, seq_len, d_model), attention_weights (batch, heads, seq_q, seq_k)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Learned linear projections for Q, K, V and output
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute multi-head attention.

        Steps:
            1. Project Q, K, V through learned linear layers
            2. Reshape to (batch, heads, seq_len, d_k)
            3. Apply scaled dot-product attention per head
            4. Concatenate heads and project output
        """
        batch_size = Q.size(0)

        # Step 1 & 2: Project and reshape to (B, num_heads, seq_len, d_k)
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Step 3: Apply attention (same mask broadcast to all heads)
        attn_output, attn_weights = self.attention(Q, K, V, mask)

        # Step 4: Concatenate heads → (B, seq_len, d_model) and final projection
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )
        output = self.W_o(attn_output)

        return output, attn_weights


# ============================================================================
# Section 3: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    Since the Transformer has no recurrence or convolution, it has no notion
    of token order. This module injects position information using fixed
    sinusoidal functions of different frequencies:

        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Each dimension of the encoding corresponds to a sinusoid with a wavelength
    forming a geometric progression from 2π to 10000·2π.

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length to pre-compute.
        dropout: Dropout rate.

    Input shape: (batch, seq_len, d_model)
    Output shape: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Pre-compute the encoding table
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input and apply dropout."""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================================
# Section 4: Position-wise Feed-Forward Network
# ============================================================================

class FeedForward(nn.Module):
    """
    Position-wise feed-forward network applied independently at each position.

    Architecture: Linear(d_model → d_ff) → ReLU → Dropout → Linear(d_ff → d_model)

    The inner dimension d_ff is typically 4x the model dimension, providing
    a bottleneck-expansion-compression pattern that allows nonlinear transformation
    of each position's representation independently.

    Args:
        d_model: Input and output dimension.
        d_ff: Inner (expanded) dimension.
        dropout: Dropout rate between the two linear layers.

    Input/Output shape: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two-layer MLP with ReLU activation."""
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================================
# Section 5: Transformer Block (Encoder Layer)
# ============================================================================

class TransformerBlock(nn.Module):
    """
    One complete Transformer encoder layer.

    Architecture (Post-norm, as in original paper):
        x → MultiHeadAttention → Dropout → Add Residual → LayerNorm
          → FeedForward → Dropout → Add Residual → LayerNorm → output

    The residual connections allow gradients to flow directly through the network,
    enabling training of deep stacks. LayerNorm stabilizes the activations.

    Args:
        d_model: Model dimension.
        num_heads: Number of attention heads.
        d_ff: Feed-forward inner dimension.
        dropout: Dropout rate.

    Input: (batch, seq_len, d_model)
    Output: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Forward pass with self-attention, residual connections, and normalization.

        Args:
            x: Input tensor (B, seq_len, d_model).
            mask: Optional attention mask (causal or padding).
        """
        # Self-attention sub-layer with residual connection
        attn_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # Feed-forward sub-layer with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x


# ============================================================================
# Section 6: Decoder Block (with Cross-Attention)
# ============================================================================

class TransformerDecoderBlock(nn.Module):
    """
    One complete Transformer decoder layer.

    Has three sub-layers:
        1. Masked self-attention (causal — can't attend to future)
        2. Cross-attention (attends to encoder output)
        3. Feed-forward network

    Each sub-layer has residual connection and layer normalization.

    Args:
        d_model: Model dimension.
        num_heads: Number of attention heads.
        d_ff: Feed-forward inner dimension.
        dropout: Dropout rate.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder input (B, tgt_len, d_model).
            encoder_output: Encoder output (B, src_len, d_model).
            tgt_mask: Causal mask for self-attention.
            memory_mask: Optional mask for cross-attention.
        """
        # Sub-layer 1: Masked self-attention
        attn_out, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # Sub-layer 2: Cross-attention (query from decoder, key/value from encoder)
        cross_out, _ = self.cross_attention(x, encoder_output, encoder_output, memory_mask)
        x = self.norm2(x + self.dropout2(cross_out))

        # Sub-layer 3: Feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_out))

        return x


# ============================================================================
# Section 7: Full Decoder-Only Language Model
# ============================================================================

class TransformerLMScratch(nn.Module):
    """
    Decoder-only Transformer language model built entirely from scratch.

    Same functionality as TransformerLM in version_a, but every component
    is constructed from basic nn.Linear layers. This makes the internal
    mechanics fully transparent and easy to modify.

    Args:
        vocab_size: Number of tokens in vocabulary.
        d_model: Model dimension (embedding size).
        num_heads: Number of attention heads per layer.
        num_layers: Number of TransformerBlocks stacked.
        d_ff: Feed-forward inner dimension (typically 4 * d_model).
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: (batch_size, seq_len) token indices
    Output: (batch_size, seq_len, vocab_size) logits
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

        # Stack of transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _make_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create a causal (lower-triangular) mask.

        Returns a (seq_len, seq_len) mask where 1 = allowed, 0 = blocked.
        Position i can only attend to positions j <= i.
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, seq_len) input token indices.

        Returns:
            (B, seq_len, vocab_size) next-token logits.
        """
        seq_len = x.size(1)

        # Create causal mask
        mask = self._make_causal_mask(seq_len, x.device)

        # Token embedding scaled by √d_model (as per original paper)
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)

        # Pass through each transformer block
        for layer in self.layers:
            h = layer(h, mask)

        # Final normalization and output projection
        h = self.final_norm(h)
        return self.output_proj(h)


# ============================================================================
# Section 8: Full Encoder-Decoder Model
# ============================================================================

class TransformerSeq2SeqScratch(nn.Module):
    """
    Full encoder-decoder Transformer built from scratch.

    Encoder: stack of TransformerBlocks (bidirectional attention)
    Decoder: stack of TransformerDecoderBlocks (causal self-attn + cross-attn)

    Args:
        src_vocab_size: Source vocabulary size.
        tgt_vocab_size: Target vocabulary size.
        d_model: Model dimension.
        num_heads: Number of attention heads.
        num_encoder_layers: Number of encoder blocks.
        num_decoder_layers: Number of decoder blocks.
        d_ff: Feed-forward dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: src (B, src_len), tgt (B, tgt_len)
    Output: (B, tgt_len, tgt_vocab_size) logits
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 1024,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.encoder_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        ])

        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _make_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.tril(torch.ones(seq_len, seq_len, device=device))

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through encoder then decoder.

        Args:
            src: (B, src_len) source token indices.
            tgt: (B, tgt_len) target token indices.
            src_mask: Optional encoder attention mask.
            tgt_mask: Causal mask for decoder self-attention. Auto-generated if None.

        Returns:
            (B, tgt_len, tgt_vocab_size) output logits.
        """
        tgt_len = tgt.size(1)

        if tgt_mask is None:
            tgt_mask = self._make_causal_mask(tgt_len, tgt.device)

        # Encode source
        enc = self.src_embedding(src) * math.sqrt(self.d_model)
        enc = self.pos_encoding(enc)
        for layer in self.encoder_layers:
            enc = layer(enc, src_mask)

        # Decode target with cross-attention to encoder output
        dec = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        dec = self.pos_encoding(dec)
        for layer in self.decoder_layers:
            dec = layer(dec, enc, tgt_mask=tgt_mask)

        dec = self.final_norm(dec)
        return self.output_proj(dec)


# ============================================================================
# Section 9: Verification — Compare Version A and Version B outputs
# ============================================================================

def verify_equivalence():
    """
    Verify that TransformerLMScratch produces valid outputs.

    Checks:
        1. Output shape is correct
        2. Causal masking prevents attending to future positions
        3. Model can overfit a tiny dataset (proves gradient flow works)
    """
    print("=" * 60)
    print("Verification: TransformerLMScratch")
    print("=" * 60)

    vocab_size = 20
    batch_size = 4
    seq_len = 16

    model = TransformerLMScratch(
        vocab_size=vocab_size, d_model=64, num_heads=4,
        num_layers=2, d_ff=128, max_len=64, dropout=0.0,
    )
    model.eval()

    # Test 1: Output shape
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    output = model(x)
    assert output.shape == (batch_size, seq_len, vocab_size), \
        f"Expected {(batch_size, seq_len, vocab_size)}, got {output.shape}"
    print(f"[PASS] Output shape: {output.shape}")

    # Test 2: Causal masking — changing future tokens shouldn't affect past predictions
    x1 = torch.randint(0, vocab_size, (1, seq_len))
    x2 = x1.clone()
    x2[0, seq_len // 2:] = torch.randint(0, vocab_size, (seq_len - seq_len // 2,))

    out1 = model(x1)
    out2 = model(x2)
    # First half predictions should be identical (causal = no future leakage)
    diff = (out1[0, :seq_len // 2] - out2[0, :seq_len // 2]).abs().max().item()
    assert diff < 1e-5, f"Causal violation: diff={diff}"
    print(f"[PASS] Causal masking: max diff in past positions = {diff:.2e}")

    # Test 3: Can overfit a tiny batch (gradient flow works)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    target = torch.randint(0, vocab_size, (2, seq_len))
    inp = torch.randint(0, vocab_size, (2, seq_len))

    initial_loss = None
    for step in range(100):
        logits = model(inp)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), target.reshape(-1))
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.5, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 4: Encoder-decoder shape check
    enc_dec = TransformerSeq2SeqScratch(
        src_vocab_size=vocab_size, tgt_vocab_size=vocab_size,
        d_model=64, num_heads=4, num_encoder_layers=2,
        num_decoder_layers=2, d_ff=128, dropout=0.0,
    )
    enc_dec.eval()
    src = torch.randint(0, vocab_size, (batch_size, 12))
    tgt = torch.randint(0, vocab_size, (batch_size, 8))
    out = enc_dec(src, tgt)
    assert out.shape == (batch_size, 8, vocab_size)
    print(f"[PASS] Encoder-Decoder output shape: {out.shape}")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 10: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, PerplexityMetric, GenericTask, EarlyStopping
    from datasets import NextTokenDataset
    from torch.utils.data import DataLoader
    import types

    # Run verification first
    verify_equivalence()
    print()

    # Train on synthetic data
    set_seed(42)

    train_ds = NextTokenDataset(num_samples=2000, seq_len=32, vocab_size=50, seed=42)
    val_ds = NextTokenDataset(num_samples=500, seq_len=32, vocab_size=50, seed=123)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    vocab_size = train_ds.total_vocab_size
    model = TransformerLMScratch(
        vocab_size=vocab_size, d_model=128, num_heads=4,
        num_layers=2, d_ff=256, max_len=64, dropout=0.1,
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create task with custom LM step (reshapes logits for cross-entropy)
    loss_fn = nn.CrossEntropyLoss()
    task = GenericTask(
        model=model,
        loss_fn=loss_fn,
        metrics=[PerplexityMetric()],
        max_grad_norm=1.0,
        optimizer_params={"lr": 3e-4},
    )

    def lm_training_step(self, batch):
        self.model.train()
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        self.optimizer.zero_grad()
        logits = self.model(inputs)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), targets.reshape(B * S))
        loss.backward()
        if self.max_grad_norm:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        for m in self.train_metrics:
            m.update(logits.detach(), targets)
        return {"loss": loss.item()}

    @torch.no_grad()
    def lm_validation_step(self, batch):
        self.model.eval()
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        logits = self.model(inputs)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), targets.reshape(B * S))
        for m in self.val_metrics:
            m.update(logits, targets)
        return {"loss": loss.item()}

    task.training_step = types.MethodType(lm_training_step, task)
    task.validation_step = types.MethodType(lm_validation_step, task)

    trainer = MyTrainer(
        max_epochs=20,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5)],
    )
    trainer.fit(task, train_loader, val_loader)
    print("\nTraining complete!")
