"""
Paper 28: Dense Passage Retrieval for Open-Domain Question Answering (DPR)
Version B: From-Scratch PyTorch Implementation

Builds every component of dense passage retrieval from fundamental operations:
    1. ScaledDotProductAttention - core attention mechanism
    2. MultiHeadAttention - parallel attention with learned projections
    3. PositionalEncoding - sinusoidal position embeddings
    4. FeedForward - position-wise MLP
    5. TransformerEncoderBlock - complete encoder layer from scratch
    6. TransformerEncoderScratch - stack of encoder blocks
    7. DualEncoder - separate query/passage encoders with pooling
    8. ContrastiveLoss - manual InfoNCE computation with temperature
    9. InBatchNegatives - creates negative pairs from other batch items

Key Design:
    The dual-encoder architecture encodes queries and passages independently,
    enabling efficient retrieval via approximate nearest neighbor search.
    In-batch negatives provide O(B^2) training pairs from B examples.

Input: query tokens (B, seq_q), passage tokens (B, seq_p)
Output: similarity scores (B, B) where diagonal = positive pairs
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
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Input shapes:
        Q: (batch, heads, seq_q, d_k)
        K: (batch, heads, seq_k, d_k)
        V: (batch, heads, seq_k, d_v)

    Output: (batch, heads, seq_q, d_v)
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
        return torch.matmul(attn_weights, V)


# ============================================================================
# Section 2: Multi-Head Attention
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention with learned Q, K, V projections.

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

        out = self.attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_o(out)


# ============================================================================
# Section 3: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.
    Input/Output: (batch, seq_len, d_model)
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

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================================
# Section 4: Feed-Forward Network
# ============================================================================

class FeedForward(nn.Module):
    """
    Position-wise FFN: Linear -> ReLU -> Dropout -> Linear
    Input/Output: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================================
# Section 5: Transformer Encoder Block (from scratch)
# ============================================================================

class TransformerEncoderBlock(nn.Module):
    """
    Single Transformer encoder layer (pre-norm variant).

    Architecture:
        LayerNorm -> MultiHeadAttention -> Residual
        LayerNorm -> FeedForward -> Residual

    Input/Output: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        normed = self.norm1(x)
        x = x + self.dropout1(self.attention(normed, normed, normed, mask))
        normed = self.norm2(x)
        x = x + self.dropout2(self.ff(normed))
        return x


# ============================================================================
# Section 6: Transformer Encoder Stack
# ============================================================================

class TransformerEncoderScratch(nn.Module):
    """
    Full Transformer encoder built from scratch.

    Processes input tokens through embedding, positional encoding, and N encoder
    blocks. Returns the full sequence of hidden states.

    Args:
        vocab_size: Vocabulary size.
        d_model: Model dimension.
        num_heads: Attention heads per layer.
        num_layers: Number of encoder blocks.
        d_ff: Feed-forward inner dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: (batch, seq_len) token indices
    Output: (batch, seq_len, d_model) hidden states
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
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: (B, seq_len) token indices.
        Returns:
            (B, seq_len, d_model) encoder hidden states.
        """
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        for layer in self.layers:
            h = layer(h)
        return self.final_norm(h)


# ============================================================================
# Section 7: Dual Encoder
# ============================================================================

class DualEncoder(nn.Module):
    """
    Dual-encoder model with separate query and passage transformers.

    Each encoder independently produces a dense vector for its input.
    CLS pooling (first token) followed by projection and L2 normalization.

    Args:
        vocab_size: Shared vocabulary size.
        d_model: Hidden dimension.
        num_heads: Attention heads per layer.
        num_layers: Encoder layers.
        d_ff: Feed-forward dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Input: query (B_q, seq_q), passage (B_p, seq_p)
    Output: similarity matrix (B_q, B_p)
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
        self.query_encoder = TransformerEncoderScratch(
            vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout
        )
        self.passage_encoder = TransformerEncoderScratch(
            vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout
        )
        # Projection heads for query and passage
        self.query_proj = nn.Linear(d_model, d_model)
        self.passage_proj = nn.Linear(d_model, d_model)

    def encode_query(self, query_tokens):
        """Encode queries -> (B, d_model) normalized vectors."""
        h = self.query_encoder(query_tokens)  # (B, seq, d)
        cls = h[:, 0]  # CLS pooling
        projected = self.query_proj(cls)
        return F.normalize(projected, p=2, dim=-1)

    def encode_passage(self, passage_tokens):
        """Encode passages -> (B, d_model) normalized vectors."""
        h = self.passage_encoder(passage_tokens)  # (B, seq, d)
        cls = h[:, 0]  # CLS pooling
        projected = self.passage_proj(cls)
        return F.normalize(projected, p=2, dim=-1)

    def forward(self, query_tokens, passage_tokens):
        """
        Compute (B_q, B_p) similarity matrix.

        Args:
            query_tokens: (B_q, seq_q)
            passage_tokens: (B_p, seq_p)
        Returns:
            (B_q, B_p) dot-product similarities.
        """
        q_vecs = self.encode_query(query_tokens)
        p_vecs = self.encode_passage(passage_tokens)
        return torch.matmul(q_vecs, p_vecs.t())


# ============================================================================
# Section 8: Contrastive Loss (InfoNCE from scratch)
# ============================================================================

class ContrastiveLoss(nn.Module):
    """
    InfoNCE contrastive loss with temperature scaling.

    Manually computes the loss without using F.cross_entropy:
        L_i = -sim(q_i, p_i)/tau + log(sum_j exp(sim(q_i, p_j)/tau))

    The diagonal of the similarity matrix contains positive pairs,
    all off-diagonal entries are in-batch negatives.

    Args:
        temperature: Scaling factor (lower = sharper distribution).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, similarity_matrix: torch.Tensor) -> torch.Tensor:
        """
        Compute InfoNCE loss from similarity matrix.

        Args:
            similarity_matrix: (B, B) where diagonal = positive pairs.
        Returns:
            Scalar loss.
        """
        B = similarity_matrix.size(0)
        logits = similarity_matrix / self.temperature

        # Positive scores: diagonal entries
        positive_logits = logits.diag()  # (B,)

        # Log-sum-exp over all passages for each query (denominator)
        log_sum_exp = torch.logsumexp(logits, dim=1)  # (B,)

        # InfoNCE: -positive + log_sum_exp, averaged over batch
        loss = (-positive_logits + log_sum_exp).mean()
        return loss


# ============================================================================
# Section 9: In-Batch Negatives Helper
# ============================================================================

class InBatchNegatives:
    """
    Utility for creating in-batch negative pairs.

    In DPR training, each query q_i is paired with passage p_i (positive).
    All other passages p_j (j != i) in the same batch serve as negatives.
    This gives B-1 negatives per query without extra computation.

    This class provides analysis utilities for the negative mining strategy.
    """

    @staticmethod
    def create_labels(batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Create target labels for in-batch negatives.
        Label for query i is i (its positive passage is at index i).

        Returns: (batch_size,) tensor of indices.
        """
        return torch.arange(batch_size, device=device)

    @staticmethod
    def get_hard_negatives(similarity_matrix: torch.Tensor, k: int = 3):
        """
        Identify the hardest in-batch negatives for each query.

        Hard negatives are non-positive passages with highest similarity.

        Args:
            similarity_matrix: (B, B) similarity scores.
            k: Number of hard negatives to return per query.

        Returns:
            (B, k) indices of hardest negatives for each query.
        """
        B = similarity_matrix.size(0)
        # Mask out positive pairs (diagonal)
        mask = ~torch.eye(B, dtype=torch.bool, device=similarity_matrix.device)
        masked_sim = similarity_matrix.clone()
        masked_sim[~mask] = float("-inf")

        # Get top-k hardest negatives
        _, hard_neg_idx = masked_sim.topk(k, dim=1)
        return hard_neg_idx

    @staticmethod
    def compute_metrics(similarity_matrix: torch.Tensor):
        """
        Compute retrieval metrics from similarity matrix.

        Returns dict with recall@1, recall@5, MRR.
        """
        B = similarity_matrix.size(0)
        labels = torch.arange(B, device=similarity_matrix.device)

        # Rankings
        rankings = similarity_matrix.argsort(dim=1, descending=True)

        # Recall@k
        metrics = {}
        for k in [1, 5, 10]:
            if k > B:
                continue
            top_k = rankings[:, :k]
            correct = (top_k == labels.unsqueeze(1)).any(dim=1)
            metrics[f"recall@{k}"] = correct.float().mean().item()

        # MRR
        ranks = (rankings == labels.unsqueeze(1)).nonzero(as_tuple=True)[1].float() + 1
        metrics["mrr"] = (1.0 / ranks).mean().item()

        return metrics


# ============================================================================
# Section 10: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify DualEncoder and ContrastiveLoss produce valid outputs.

    Checks:
        1. Encoder output shapes and normalization
        2. Similarity matrix shape and symmetry properties
        3. Contrastive loss decreases during training (overfit test)
        4. In-batch negatives produce correct label structure
    """
    print("=" * 60)
    print("Verification: DualEncoder DPR (From Scratch)")
    print("=" * 60)

    vocab_size = 50
    d_model = 64
    batch_size = 8
    seq_len_q = 12
    seq_len_p = 20

    model = DualEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        max_len=32,
        dropout=0.0,
    )
    model.eval()

    # Test 1: Output shapes
    queries = torch.randint(0, vocab_size, (batch_size, seq_len_q))
    passages = torch.randint(0, vocab_size, (batch_size, seq_len_p))

    q_vecs = model.encode_query(queries)
    p_vecs = model.encode_passage(passages)

    assert q_vecs.shape == (batch_size, d_model), f"Query shape: {q_vecs.shape}"
    assert p_vecs.shape == (batch_size, d_model), f"Passage shape: {p_vecs.shape}"
    print(f"[PASS] Query vectors shape: {q_vecs.shape}")
    print(f"[PASS] Passage vectors shape: {p_vecs.shape}")

    # Test 2: L2 normalization (vectors should have unit norm)
    q_norms = q_vecs.norm(dim=-1)
    p_norms = p_vecs.norm(dim=-1)
    assert torch.allclose(q_norms, torch.ones_like(q_norms), atol=1e-5)
    assert torch.allclose(p_norms, torch.ones_like(p_norms), atol=1e-5)
    print(f"[PASS] L2 normalization: query norms ~1.0, passage norms ~1.0")

    # Test 3: Similarity matrix shape
    sim = model(queries, passages)
    assert sim.shape == (batch_size, batch_size), f"Sim shape: {sim.shape}"
    # Values should be in [-1, 1] since vectors are normalized
    assert sim.min() >= -1.01 and sim.max() <= 1.01
    print(f"[PASS] Similarity matrix shape: {sim.shape}, range: [{sim.min():.3f}, {sim.max():.3f}]")

    # Test 4: Contrastive loss computation
    loss_fn = ContrastiveLoss(temperature=0.1)
    loss = loss_fn(sim)
    assert loss.ndim == 0, "Loss should be scalar"
    assert loss.item() > 0, "Loss should be positive"
    print(f"[PASS] ContrastiveLoss: {loss.item():.4f} (positive scalar)")

    # Test 5: Overfit test
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = ContrastiveLoss(temperature=0.1)

    # Make queries/passages paired (share tokens)
    for i in range(batch_size):
        passages[i, :seq_len_q] = queries[i]

    initial_loss = None
    for step in range(100):
        sim = model(queries, passages)
        loss = loss_fn(sim)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.7, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 6: In-batch negatives
    labels = InBatchNegatives.create_labels(batch_size, queries.device)
    assert labels.tolist() == list(range(batch_size))
    print(f"[PASS] In-batch negative labels: {labels.tolist()}")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 11: Demo
# ============================================================================

def demo():
    """
    Train DualEncoder on synthetic query-passage retrieval task.
    """
    from core import set_seed
    set_seed(42)

    print("\n" + "=" * 60)
    print("Paper 28: Dense Passage Retrieval (Version B - From Scratch)")
    print("=" * 60)

    # Configuration
    vocab_size = 100
    d_model = 128
    seq_len_q = 16
    seq_len_p = 32
    batch_size = 16
    num_samples = 800
    num_epochs = 20
    temperature = 0.07

    # Generate synthetic paired data
    torch.manual_seed(42)
    queries = torch.randint(3, vocab_size, (num_samples, seq_len_q))
    passages = torch.randint(3, vocab_size, (num_samples, seq_len_p))

    # Make positive pairs share tokens
    for i in range(num_samples):
        num_shared = seq_len_q // 2
        positions = torch.randperm(seq_len_p)[:num_shared]
        source_pos = torch.randperm(seq_len_q)[:num_shared]
        passages[i, positions] = queries[i, source_pos]

    # Add CLS token
    cls_token = torch.ones(num_samples, 1, dtype=torch.long)
    queries = torch.cat([cls_token, queries[:, :-1]], dim=1)
    passages = torch.cat([cls_token, passages[:, :-1]], dim=1)

    # Create model
    model = DualEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=4,
        num_layers=2,
        d_ff=256,
        max_len=max(seq_len_q, seq_len_p) + 16,
        dropout=0.1,
    )
    loss_fn = ContrastiveLoss(temperature=temperature)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Temperature: {temperature}")

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        perm = torch.randperm(num_samples)

        for start_idx in range(0, num_samples, batch_size):
            idx = perm[start_idx:start_idx + batch_size]
            if len(idx) < 2:
                continue

            batch_q = queries[idx]
            batch_p = passages[idx]

            sim = model(batch_q, batch_p)
            loss = loss_fn(sim)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(num_batches, 1)
        if (epoch + 1) % 4 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {avg_loss:.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        eval_size = min(100, num_samples)
        q_vecs = model.encode_query(queries[:eval_size])
        p_vecs = model.encode_passage(passages[:eval_size])
        sim = torch.matmul(q_vecs, p_vecs.t())

        metrics = InBatchNegatives.compute_metrics(sim)
        print(f"\nRetrieval metrics on {eval_size} queries:")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    verify_equivalence()
    demo()
