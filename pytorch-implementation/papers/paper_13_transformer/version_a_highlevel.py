"""
Paper 13: Attention Is All You Need
Version A: High-Level PyTorch Implementation

Uses nn.TransformerEncoder, nn.TransformerEncoderLayer, nn.MultiheadAttention
to build Transformer models with minimal custom code.

This version demonstrates idiomatic PyTorch usage — easy to adapt for
real tasks like language modeling, classification, or translation.

Models:
    - TransformerLM: Decoder-only language model (GPT-style)
    - TransformerSeq2Seq: Encoder-decoder model (original Transformer)
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Allow imports from parent directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from "Attention Is All You Need".

    Injects position information into embeddings using fixed sin/cos functions
    at different frequencies. Not learned — computed once and stored as a buffer.

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length supported.
        dropout: Dropout rate applied after adding position info.

    Input shape: (batch_size, seq_len, d_model)
    Output shape: (batch_size, seq_len, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute positional encoding matrix once
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter, but moves with .to(device))
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================================
# Section 2: Decoder-Only Transformer Language Model (GPT-style)
# ============================================================================

class TransformerLM(nn.Module):
    """
    Decoder-only Transformer for next-token prediction (language modeling).

    Architecture:
        Token Embedding → Scale by √d_model → Positional Encoding
        → N x TransformerEncoderLayer (with causal mask) → Linear output projection

    Uses nn.TransformerEncoder with a causal attention mask to prevent
    attending to future positions, making it suitable for autoregressive generation.

    Args:
        vocab_size: Size of the token vocabulary.
        d_model: Dimension of embeddings and hidden states.
        nhead: Number of attention heads.
        num_layers: Number of Transformer blocks.
        d_ff: Dimension of feed-forward inner layer.
        max_len: Maximum sequence length.
        dropout: Dropout rate throughout the model.

    Input: (batch_size, seq_len) token indices
    Output: (batch_size, seq_len, vocab_size) logits
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Token embedding + positional encoding
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Transformer encoder layers (used as decoder with causal masking)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection to vocabulary
        self.output_proj = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform for stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with causal masking.

        Args:
            x: (batch_size, seq_len) input token indices.

        Returns:
            (batch_size, seq_len, vocab_size) logits for next-token prediction.
        """
        seq_len = x.size(1)

        # Generate causal mask: prevents attending to future tokens
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=x.device
        )

        # Embed tokens and scale
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)

        # Pass through transformer with causal mask
        h = self.transformer(h, mask=causal_mask, is_causal=True)

        # Project to vocabulary
        return self.output_proj(h)


# ============================================================================
# Section 3: Encoder-Decoder Transformer (Original Architecture)
# ============================================================================

class TransformerSeq2Seq(nn.Module):
    """
    Full encoder-decoder Transformer for sequence-to-sequence tasks.

    Architecture:
        Encoder: src_embedding → pos_encoding → N x EncoderLayer
        Decoder: tgt_embedding → pos_encoding → N x DecoderLayer (with cross-attention)
        Output: Linear projection to target vocabulary

    Uses nn.Transformer which handles both encoder and decoder internally.

    Args:
        src_vocab_size: Source vocabulary size.
        tgt_vocab_size: Target vocabulary size.
        d_model: Model dimension.
        nhead: Number of attention heads.
        num_encoder_layers: Number of encoder layers.
        num_decoder_layers: Number of decoder layers.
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
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 1024,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Separate embeddings for source and target
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Full Transformer (encoder + decoder)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )

        # Output projection
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through encoder-decoder.

        Args:
            src: (B, src_len) source token indices.
            tgt: (B, tgt_len) target token indices.
            src_mask: Optional source attention mask.
            tgt_mask: Optional target causal mask. Auto-generated if None.
            src_key_padding_mask: (B, src_len) True where src is padding.
            tgt_key_padding_mask: (B, tgt_len) True where tgt is padding.

        Returns:
            (B, tgt_len, tgt_vocab_size) output logits.
        """
        tgt_len = tgt.size(1)

        # Auto-generate causal mask for decoder
        if tgt_mask is None:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                tgt_len, device=tgt.device
            )

        # Embed and add positional encoding
        src_emb = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))

        # Transformer forward
        output = self.transformer(
            src_emb, tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

        return self.output_proj(output)


# ============================================================================
# Section 4: Task Factory (integrates with core/ trainer)
# ============================================================================

def create_lm_task(vocab_size: int, device: str | None = None, **model_kwargs):
    """
    Factory: create a GenericTask configured for language modeling with TransformerLM.

    Args:
        vocab_size: Size of token vocabulary.
        device: Target device (auto-detected if None).
        **model_kwargs: Passed to TransformerLM constructor.

    Returns:
        Configured GenericTask ready for trainer.fit().
    """
    from core import GenericTask, PerplexityMetric, AccuracyMetric

    model = TransformerLM(vocab_size=vocab_size, **model_kwargs)

    # For language modeling: flatten predictions and targets for cross-entropy
    loss_fn = nn.CrossEntropyLoss()

    def unpack_fn(batch):
        inputs, targets = batch
        return inputs, targets

    def lm_training_step(self, batch):
        """Custom step that reshapes for token-level cross-entropy."""
        self.model.train()
        inputs, targets = self.unpack_fn(batch)
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        self.optimizer.zero_grad()
        logits = self.model(inputs)  # (B, S, V)

        # Flatten for cross-entropy: (B*S, V) vs (B*S,)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), targets.reshape(B * S))
        loss.backward()

        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        self.optimizer.step()

        for m in self.train_metrics:
            m.update(logits, targets)

        return {"loss": loss.item()}

    task = GenericTask(
        model=model,
        loss_fn=loss_fn,
        metrics=[PerplexityMetric()],
        device=device,
        unpack_fn=unpack_fn,
        max_grad_norm=1.0,
        optimizer_params={"lr": 3e-4},
    )

    # Patch training/validation steps for LM-specific reshaping
    import types
    task.training_step = types.MethodType(lm_training_step, task)

    @torch.no_grad()
    def lm_validation_step(self, batch):
        self.model.eval()
        inputs, targets = self.unpack_fn(batch)
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        logits = self.model(inputs)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), targets.reshape(B * S))
        for m in self.val_metrics:
            m.update(logits, targets)
        return {"loss": loss.item()}

    task.validation_step = types.MethodType(lm_validation_step, task)

    return task


# ============================================================================
# Section 5: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, EarlyStopping
    from datasets import NextTokenDataset
    from torch.utils.data import DataLoader

    set_seed(42)

    # Create synthetic next-token prediction dataset
    train_ds = NextTokenDataset(num_samples=2000, seq_len=32, vocab_size=50, seed=42)
    val_ds = NextTokenDataset(num_samples=500, seq_len=32, vocab_size=50, seed=123)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    # Create task with TransformerLM
    task = create_lm_task(
        vocab_size=train_ds.total_vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        d_ff=256,
        max_len=64,
        dropout=0.1,
    )

    print(f"Model parameters: {sum(p.numel() for p in task.model.parameters()):,}")
    print(f"Device: {task.device}")

    # Train
    trainer = MyTrainer(
        max_epochs=20,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5)],
    )
    trainer.fit(task, train_loader, val_loader)
    print("\nTraining complete!")
