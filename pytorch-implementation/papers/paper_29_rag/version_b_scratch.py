"""
Paper 29: Retrieval-Augmented Generation (RAG)
Version B: From-Scratch PyTorch Implementation

Builds every RAG component from fundamental operations:
    1. ScaledDotProductAttention - core attention mechanism
    2. MultiHeadAttention - parallel attention with projections
    3. PositionalEncoding - sinusoidal positions
    4. FeedForward - position-wise MLP
    5. TransformerBlock - encoder block (self-attention + FFN)
    6. TransformerDecoderBlock - decoder block (self-attn + cross-attn + FFN)
    7. DenseRetriever - encode query + passages, compute similarities
    8. ConditionedGenerator - Transformer that attends to retrieved context
    9. RAGSequence - marginalize over documents at sequence level

Key Design:
    RAG-Sequence marginalizes at the full sequence level:
        P(y|x) = sum_z P(z|x) * P(y|x,z)
    Each document z produces a complete output distribution, and we
    weight these distributions by the retrieval probability P(z|x).

Input: query tokens (B, seq_q), passage bank (N, seq_p), target (B, out_len)
Output: marginalized logits (B, out_len, vocab_size)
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
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, V)


# ============================================================================
# Section 2: Multi-Head Attention
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention from scratch.
    Input: Q, K, V each (batch, seq, d_model)
    Output: (batch, seq, d_model)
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
        self.attn = ScaledDotProductAttention(dropout)

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        Q = self.W_q(Q).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        out = self.attn(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_o(out)


# ============================================================================
# Section 3: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding. Input/Output: (batch, seq, d_model)"""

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
    """Position-wise FFN. Input/Output: (batch, seq, d_model)"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================================
# Section 5: Transformer Encoder Block
# ============================================================================

class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer encoder block.
    Input/Output: (batch, seq, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, h, mask))
        h = self.norm2(x)
        x = x + self.drop2(self.ff(h))
        return x


# ============================================================================
# Section 6: Transformer Decoder Block (with cross-attention)
# ============================================================================

class TransformerDecoderBlock(nn.Module):
    """
    Pre-norm Transformer decoder block with:
        1. Masked self-attention (causal)
        2. Cross-attention to encoder memory
        3. Feed-forward network

    Input:
        x: (batch, tgt_len, d_model) decoder input
        memory: (batch, src_len, d_model) encoder output
        tgt_mask: causal mask for self-attention
    Output: (batch, tgt_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None):
        # Masked self-attention
        h = self.norm1(x)
        x = x + self.drop1(self.self_attn(h, h, h, tgt_mask))
        # Cross-attention to memory
        h = self.norm2(x)
        x = x + self.drop2(self.cross_attn(h, memory, memory))
        # Feed-forward
        h = self.norm3(x)
        x = x + self.drop3(self.ff(h))
        return x


# ============================================================================
# Section 7: Dense Retriever
# ============================================================================

class DenseRetriever(nn.Module):
    """
    Dense retriever: encode query + passages, compute similarities, return top-k.

    Uses separate Transformer encoder stacks for query and passage encoding.
    CLS pooling followed by L2 normalization produces dense vectors.

    Args:
        vocab_size: Vocabulary size.
        d_model: Embedding dimension.
        num_heads: Attention heads.
        num_layers: Encoder layers.
        d_ff: Feed-forward dimension.
        max_len: Max sequence length.
        dropout: Dropout rate.

    Input: query (B, seq_q), passages (N, seq_p)
    Output: probs (B, k), indices (B, k)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.query_embedding = nn.Embedding(vocab_size, d_model)
        self.passage_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.query_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.passage_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.query_norm = nn.LayerNorm(d_model)
        self.passage_norm = nn.LayerNorm(d_model)
        self.query_proj = nn.Linear(d_model, d_model)
        self.passage_proj = nn.Linear(d_model, d_model)

    def encode_query(self, query_tokens):
        """(B, seq_q) -> (B, d_model) normalized."""
        h = self.query_embedding(query_tokens) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        for layer in self.query_layers:
            h = layer(h)
        h = self.query_norm(h)
        cls = h[:, 0]
        return F.normalize(self.query_proj(cls), p=2, dim=-1)

    def encode_passages(self, passage_tokens):
        """(N, seq_p) -> (N, d_model) normalized."""
        h = self.passage_embedding(passage_tokens) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        for layer in self.passage_layers:
            h = layer(h)
        h = self.passage_norm(h)
        cls = h[:, 0]
        return F.normalize(self.passage_proj(cls), p=2, dim=-1)

    def forward(self, query_tokens, passage_tokens, top_k=3):
        """
        Retrieve top-k passages.

        Returns:
            probs: (B, k) softmax probabilities over retrieved passages
            indices: (B, k) passage indices
        """
        q_vecs = self.encode_query(query_tokens)
        p_vecs = self.encode_passages(passage_tokens)
        sim = torch.matmul(q_vecs, p_vecs.t())
        top_scores, top_indices = sim.topk(top_k, dim=1)
        probs = F.softmax(top_scores, dim=-1)
        return probs, top_indices


# ============================================================================
# Section 8: Conditioned Generator
# ============================================================================

class ConditionedGenerator(nn.Module):
    """
    Transformer generator that attends to retrieved context.

    Encodes the context (query + passage) with encoder blocks,
    then decodes the output with cross-attention to the context.

    Args:
        vocab_size: Vocabulary size.
        d_model: Model dimension.
        num_heads: Attention heads.
        num_layers: Number of encoder and decoder layers.
        d_ff: Feed-forward dimension.
        max_len: Maximum context + output length.
        dropout: Dropout rate.

    Input: context (B, ctx_len), output_tokens (B, out_len)
    Output: logits (B, out_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Context encoder
        self.encoder_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)

        # Output decoder
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)

        self.output_proj = nn.Linear(d_model, vocab_size)

    def _make_causal_mask(self, seq_len, device):
        """(1, 1, seq_len, seq_len) lower-triangular mask."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, context_tokens, output_tokens):
        """
        Args:
            context_tokens: (B, ctx_len) query + passage concatenated.
            output_tokens: (B, out_len) target tokens for teacher forcing.
        Returns:
            (B, out_len, vocab_size) logits.
        """
        # Encode context
        ctx = self.embedding(context_tokens) * math.sqrt(self.d_model)
        ctx = self.pos_encoding(ctx)
        for layer in self.encoder_layers:
            ctx = layer(ctx)
        memory = self.encoder_norm(ctx)

        # Decode with causal mask and cross-attention
        out_len = output_tokens.size(1)
        tgt = self.embedding(output_tokens) * math.sqrt(self.d_model)
        tgt = self.pos_encoding(tgt)

        causal_mask = self._make_causal_mask(out_len, output_tokens.device)
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, tgt_mask=causal_mask)

        tgt = self.decoder_norm(tgt)
        return self.output_proj(tgt)


# ============================================================================
# Section 9: RAG-Sequence Model
# ============================================================================

class RAGSequence(nn.Module):
    """
    RAG-Sequence: marginalize over documents at the sequence level.

    P(y|x) = sum_z P(z|x) * P(y|x,z)

    For each of the top-k retrieved documents, generates a full output
    distribution, then combines them weighted by retrieval probability.

    Args:
        vocab_size: Vocabulary size.
        d_model: Hidden dimension.
        num_heads: Attention heads.
        num_ret_layers: Retriever layers.
        num_gen_layers: Generator layers.
        d_ff: Feed-forward dimension.
        max_len: Maximum length.
        top_k: Number of documents to marginalize over.
        dropout: Dropout rate.

    Input: query (B, seq_q), passages (N, seq_p), target (B, out_len)
    Output: marginalized logits (B, out_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_ret_layers: int = 2,
        num_gen_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 256,
        top_k: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.top_k = top_k
        self.vocab_size = vocab_size

        self.retriever = DenseRetriever(
            vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
            num_layers=num_ret_layers, d_ff=d_ff, max_len=max_len, dropout=dropout
        )
        self.generator = ConditionedGenerator(
            vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
            num_layers=num_gen_layers, d_ff=d_ff, max_len=max_len, dropout=dropout
        )

    def forward(self, query_tokens, passage_bank, output_tokens):
        """
        RAG-Sequence forward pass.

        Args:
            query_tokens: (B, seq_q)
            passage_bank: (N, seq_p) all passages
            output_tokens: (B, out_len) target output

        Returns:
            (B, out_len, vocab_size) marginalized log-probabilities.
        """
        B = query_tokens.size(0)

        # Retrieve top-k
        probs, indices = self.retriever(query_tokens, passage_bank, self.top_k)

        # Generate for each retrieved document
        all_logits = []
        for k_idx in range(self.top_k):
            passage_idx = indices[:, k_idx]
            retrieved = passage_bank[passage_idx]  # (B, seq_p)

            # Context = query + passage
            context = torch.cat([query_tokens, retrieved], dim=1)

            # Generate output logits
            logits_k = self.generator(context, output_tokens)  # (B, out_len, V)
            all_logits.append(logits_k)

        # Marginalize: weighted sum over documents
        stacked = torch.stack(all_logits, dim=1)  # (B, k, out_len, V)
        weights = probs.unsqueeze(-1).unsqueeze(-1)  # (B, k, 1, 1)
        marginalized = (stacked * weights).sum(dim=1)  # (B, out_len, V)

        return marginalized


# ============================================================================
# Section 10: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify RAGSequence model produces valid outputs and can learn.

    Checks:
        1. Retriever output shapes (probabilities sum to 1, correct indices)
        2. Generator output shapes
        3. Full RAG pipeline shape and gradient flow
        4. Model can overfit on tiny dataset
    """
    print("=" * 60)
    print("Verification: RAG-Sequence (From Scratch)")
    print("=" * 60)

    vocab_size = 40
    d_model = 64
    seq_q = 8
    seq_p = 12
    seq_out = 6
    num_passages = 20
    batch_size = 4
    top_k = 3

    # Test 1: Retriever
    retriever = DenseRetriever(
        vocab_size=vocab_size, d_model=d_model, num_heads=4,
        num_layers=1, d_ff=128, max_len=32, dropout=0.0
    )
    retriever.eval()

    queries = torch.randint(0, vocab_size, (batch_size, seq_q))
    passages = torch.randint(0, vocab_size, (num_passages, seq_p))

    probs, indices = retriever(queries, passages, top_k)
    assert probs.shape == (batch_size, top_k)
    assert indices.shape == (batch_size, top_k)
    assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size), atol=1e-5)
    print(f"[PASS] Retriever: probs {probs.shape}, indices {indices.shape}, probs sum to 1")

    # Test 2: Generator
    generator = ConditionedGenerator(
        vocab_size=vocab_size, d_model=d_model, num_heads=4,
        num_layers=1, d_ff=128, max_len=64, dropout=0.0
    )
    generator.eval()

    context = torch.randint(0, vocab_size, (batch_size, seq_q + seq_p))
    output_tokens = torch.randint(0, vocab_size, (batch_size, seq_out))
    logits = generator(context, output_tokens)
    assert logits.shape == (batch_size, seq_out, vocab_size)
    print(f"[PASS] Generator output shape: {logits.shape}")

    # Test 3: Full RAG model
    model = RAGSequence(
        vocab_size=vocab_size, d_model=d_model, num_heads=4,
        num_ret_layers=1, num_gen_layers=1, d_ff=128,
        max_len=64, top_k=top_k, dropout=0.0
    )
    model.eval()

    targets = torch.randint(0, vocab_size, (batch_size, seq_out))
    output = model(queries, passages, targets)
    assert output.shape == (batch_size, seq_out, vocab_size)
    print(f"[PASS] RAG output shape: {output.shape}")

    # Test 4: Overfit
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Make queries clearly related to specific passages
    for i in range(batch_size):
        pidx = i % num_passages
        queries[i, :4] = passages[pidx, :4]
        targets[i, :3] = passages[pidx, 4:7]

    initial_loss = None
    for step in range(100):
        logits = model(queries, passages, targets)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.7, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit: loss {initial_loss:.4f} -> {final_loss:.4f}")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 11: Demo
# ============================================================================

def demo():
    """
    Train RAG-Sequence on synthetic knowledge-lookup QA.
    """
    from core import set_seed
    set_seed(42)

    print("\n" + "=" * 60)
    print("Paper 29: RAG (Version B - From Scratch)")
    print("=" * 60)

    # Configuration
    vocab_size = 80
    d_model = 128
    seq_q = 8
    seq_p = 16
    seq_out = 6
    num_passages = 50
    num_samples = 400
    batch_size = 16
    num_epochs = 25
    top_k = 3

    # Generate synthetic knowledge base
    torch.manual_seed(42)
    passage_bank = torch.randint(3, vocab_size, (num_passages, seq_p))

    # Generate QA pairs
    queries = torch.randint(3, vocab_size, (num_samples, seq_q))
    answers = torch.randint(3, vocab_size, (num_samples, seq_out))
    gold_idx = torch.randint(0, num_passages, (num_samples,))

    # Make queries match gold passage keys, answers match values
    for i in range(num_samples):
        pidx = gold_idx[i].item()
        queries[i, :4] = passage_bank[pidx, :4]
        val_len = min(seq_out, seq_p - 4)
        answers[i, :val_len] = passage_bank[pidx, 4:4 + val_len]

    # Add CLS tokens
    cls_q = torch.ones(num_samples, 1, dtype=torch.long)
    queries = torch.cat([cls_q, queries[:, :-1]], dim=1)
    cls_p = torch.ones(num_passages, 1, dtype=torch.long)
    passage_bank = torch.cat([cls_p, passage_bank[:, :-1]], dim=1)

    # Create model
    model = RAGSequence(
        vocab_size=vocab_size, d_model=d_model, num_heads=4,
        num_ret_layers=2, num_gen_layers=2, d_ff=256,
        max_len=seq_q + seq_p + seq_out + 16, top_k=top_k, dropout=0.1
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Passages: {num_passages}, Top-k: {top_k}")

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        perm = torch.randperm(num_samples)

        for start_idx in range(0, num_samples, batch_size):
            idx = perm[start_idx:start_idx + batch_size]
            batch_q = queries[idx]
            batch_ans = answers[idx]

            logits = model(batch_q, passage_bank, batch_ans)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                batch_ans.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(num_batches, 1)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {avg_loss:.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        eval_size = min(50, num_samples)
        eval_q = queries[:eval_size]
        eval_ans = answers[:eval_size]
        eval_gold = gold_idx[:eval_size]

        # Retrieval accuracy
        probs, indices = model.retriever(eval_q, passage_bank, top_k)
        hits = (indices == eval_gold.unsqueeze(1)).any(dim=1)
        ret_acc = hits.float().mean().item()
        print(f"\nRetrieval (gold in top-{top_k}): {ret_acc:.4f}")

        # Generation accuracy
        logits = model(eval_q, passage_bank, eval_ans)
        preds = logits.argmax(dim=-1)
        gen_acc = (preds == eval_ans).float().mean().item()
        print(f"Generation token accuracy: {gen_acc:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    verify_equivalence()
    demo()
