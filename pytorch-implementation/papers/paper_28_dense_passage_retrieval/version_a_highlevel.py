"""
Paper 28: Dense Passage Retrieval for Open-Domain Question Answering (DPR)
Version A: High-Level PyTorch Implementation

Implements a dual-encoder architecture for dense retrieval:
    - QueryEncoder: nn.Embedding + nn.TransformerEncoder + CLS pooling -> query vector
    - PassageEncoder: same architecture -> passage vector
    - Similarity: dot product between query and passage vectors
    - Training: InfoNCE/contrastive loss with in-batch negatives

Architecture:
    Query  -> Embedding -> TransformerEncoder -> Pool -> q_vec (B, d_model)
    Passage -> Embedding -> TransformerEncoder -> Pool -> p_vec (B, d_model)
    Score = q_vec . p_vec^T  (B_q, B_p) similarity matrix

Key Insight:
    By encoding queries and passages independently into a shared dense vector space,
    retrieval becomes a nearest-neighbor search (efficient with FAISS/ANN).
    In-batch negatives provide cheap hard negatives during training.

Training Input: (query_tokens, positive_passage_tokens) pairs
Inference: encode query, compute dot-product with all passage vectors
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

    Input/Output shape: (batch_size, seq_len, d_model)
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================================
# Section 2: Encoder (shared architecture for query and passage)
# ============================================================================

class TextEncoder(nn.Module):
    """
    Transformer-based text encoder that produces a single dense vector.

    Architecture:
        Token Embedding -> Scale -> Positional Encoding
        -> N x TransformerEncoderLayer -> CLS token pooling (first position)
        -> Linear projection -> L2 normalization

    Args:
        vocab_size: Number of tokens in vocabulary.
        d_model: Model dimension.
        num_heads: Attention heads per layer.
        num_layers: Number of transformer layers.
        d_ff: Feed-forward inner dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: (batch_size, seq_len) token indices
    Output: (batch_size, d_model) normalized embedding vector
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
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
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode token sequence to a single dense vector.

        Args:
            x: (B, seq_len) token indices.
        Returns:
            (B, d_model) L2-normalized embedding vector.
        """
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        h = self.transformer(h)

        # Pool: take the first token (CLS-style pooling)
        cls_output = h[:, 0]
        projected = self.output_proj(cls_output)

        # L2 normalize for cosine similarity via dot product
        return F.normalize(projected, p=2, dim=-1)


# ============================================================================
# Section 3: Dual-Encoder DPR Model
# ============================================================================

class DualEncoderDPR(nn.Module):
    """
    Dual-encoder model for Dense Passage Retrieval.

    Uses separate (but architecturally identical) encoders for queries and passages.
    Similarity is computed as dot product between L2-normalized vectors.

    Args:
        vocab_size: Shared vocabulary size.
        d_model: Embedding dimension.
        num_heads: Attention heads.
        num_layers: Transformer layers per encoder.
        d_ff: Feed-forward dimension.
        max_len: Max sequence length.
        dropout: Dropout rate.

    Query input: (B_q, seq_len_q) token indices
    Passage input: (B_p, seq_len_p) token indices
    Output: (B_q, B_p) similarity scores
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.query_encoder = TextEncoder(
            vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout
        )
        self.passage_encoder = TextEncoder(
            vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout
        )

    def encode_query(self, query_tokens: torch.Tensor) -> torch.Tensor:
        """Encode queries to dense vectors. Shape: (B, d_model)"""
        return self.query_encoder(query_tokens)

    def encode_passage(self, passage_tokens: torch.Tensor) -> torch.Tensor:
        """Encode passages to dense vectors. Shape: (B, d_model)"""
        return self.passage_encoder(passage_tokens)

    def forward(
        self, query_tokens: torch.Tensor, passage_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute similarity matrix between queries and passages.

        Args:
            query_tokens: (B_q, seq_len_q)
            passage_tokens: (B_p, seq_len_p)

        Returns:
            (B_q, B_p) dot-product similarity scores.
        """
        q_vecs = self.encode_query(query_tokens)      # (B_q, d)
        p_vecs = self.encode_passage(passage_tokens)  # (B_p, d)
        return torch.matmul(q_vecs, p_vecs.t())       # (B_q, B_p)


# ============================================================================
# Section 4: InfoNCE Contrastive Loss with In-Batch Negatives
# ============================================================================

def info_nce_loss(similarity_matrix: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    InfoNCE loss using in-batch negatives.

    Given a (B, B) similarity matrix where entry (i, i) is the positive pair
    and all other entries (i, j != i) are negatives, computes:

        L = -log( exp(sim(q_i, p_i)/tau) / sum_j exp(sim(q_i, p_j)/tau) )

    This is equivalent to cross-entropy where the label is the diagonal.

    Args:
        similarity_matrix: (B, B) scores where diagonal = positive pairs.
        temperature: Scaling factor for logits.

    Returns:
        Scalar loss.
    """
    batch_size = similarity_matrix.size(0)
    labels = torch.arange(batch_size, device=similarity_matrix.device)
    logits = similarity_matrix / temperature
    return F.cross_entropy(logits, labels)


# ============================================================================
# Section 5: Demo - Synthetic QA Retrieval
# ============================================================================

def demo():
    """
    Train a DPR model on synthetic query-passage retrieval.

    Creates synthetic data where each query has one matching passage,
    and all other passages in the batch serve as negatives.
    """
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Paper 28: Dense Passage Retrieval (Version A - High Level)")
    print("=" * 60)

    # Configuration
    vocab_size = 100
    d_model = 128
    seq_len_q = 16   # query length
    seq_len_p = 32   # passage length
    batch_size = 16
    num_samples = 800
    num_epochs = 20
    temperature = 0.07

    # Generate synthetic paired data
    # Strategy: query shares some tokens with its matching passage
    torch.manual_seed(42)
    queries = torch.randint(3, vocab_size, (num_samples, seq_len_q))
    passages = torch.randint(3, vocab_size, (num_samples, seq_len_p))

    # Make queries related to their paired passages: copy some tokens
    for i in range(num_samples):
        # Insert query tokens into the passage at random positions
        num_shared = seq_len_q // 2
        positions = torch.randperm(seq_len_p)[:num_shared]
        source_positions = torch.randperm(seq_len_q)[:num_shared]
        passages[i, positions] = queries[i, source_positions]

    # Add CLS token at position 0
    cls_token = torch.ones(num_samples, 1, dtype=torch.long)  # token_id = 1
    queries = torch.cat([cls_token, queries[:, :-1]], dim=1)
    passages = torch.cat([cls_token, passages[:, :-1]], dim=1)

    # Create model
    model = DualEncoderDPR(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=4,
        num_layers=2,
        d_ff=256,
        max_len=max(seq_len_q, seq_len_p) + 16,
        dropout=0.1,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Query encoder + Passage encoder (separate weights)")
    print(f"Temperature: {temperature}")

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs with in-batch negatives...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        perm = torch.randperm(num_samples)

        for start_idx in range(0, num_samples, batch_size):
            idx = perm[start_idx:start_idx + batch_size]
            if len(idx) < 2:  # Need at least 2 for contrastive
                continue

            batch_q = queries[idx]
            batch_p = passages[idx]

            # Compute similarity matrix (B, B)
            sim_matrix = model(batch_q, batch_p)

            # InfoNCE loss: diagonal entries are positives
            loss = info_nce_loss(sim_matrix, temperature)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(num_batches, 1)
        if (epoch + 1) % 4 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {avg_loss:.4f}")

    # Evaluation: retrieval accuracy (top-1 and top-5)
    model.eval()
    with torch.no_grad():
        eval_size = min(100, num_samples)
        eval_q = queries[:eval_size]
        eval_p = passages[:eval_size]

        # Encode all
        q_vecs = model.encode_query(eval_q)
        p_vecs = model.encode_passage(eval_p)

        # Full similarity matrix
        sim = torch.matmul(q_vecs, p_vecs.t())  # (eval_size, eval_size)

        # Top-k retrieval accuracy
        for k in [1, 5, 10]:
            top_k = sim.topk(k, dim=1).indices
            correct = (top_k == torch.arange(eval_size).unsqueeze(1)).any(dim=1)
            acc = correct.float().mean().item()
            print(f"\n  Recall@{k}: {acc:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    demo()
