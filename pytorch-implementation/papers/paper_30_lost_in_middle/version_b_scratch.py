"""
Paper 30: Lost in the Middle - How Language Models Use Long Contexts
Version B: From-Scratch PyTorch Implementation

Builds a position-bias analysis framework from fundamental operations:
    1. ScaledDotProductAttention - returns attention weights for probing
    2. MultiHeadAttention - with weight extraction capability
    3. TransformerBlock - encoder layer with attention weight storage
    4. AttentionProbe - hooks into attention layers, extracts position-wise weights
    5. PositionWeighting - analyzes U-shaped bias pattern
    6. DocumentReorderStrategy - tests different orderings (first/middle/last)
    7. MultiDocQAModel - full model for multi-document QA

Key Design:
    The from-scratch attention implementation explicitly returns and stores
    attention weight matrices, making it easy to probe where the model
    attends. This enables direct measurement of the U-shaped position bias.

Input: concatenated multi-document context (B, num_docs * doc_len + query_len)
Output: answer logits + detailed attention analysis
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Section 1: Scaled Dot-Product Attention (with weight return)
# ============================================================================

class ScaledDotProductAttention(nn.Module):
    """
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Returns both the output and the attention weights for probing.

    Input shapes:
        Q: (batch, heads, seq_q, d_k)
        K: (batch, heads, seq_k, d_k)
        V: (batch, heads, seq_k, d_v)
    Output: (batch, heads, seq_q, d_v), weights (batch, heads, seq_q, seq_k)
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
# Section 2: Multi-Head Attention (with weight extraction)
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention that stores attention weights for analysis.

    Input: Q, K, V each (batch, seq, d_model)
    Output: (batch, seq, d_model), weights (batch, heads, seq_q, seq_k)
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
        self.attn_fn = ScaledDotProductAttention(dropout)

        # Store last attention weights for probing
        self.last_attn_weights = None

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        Q = self.W_q(Q).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        out, weights = self.attn_fn(Q, K, V, mask)
        self.last_attn_weights = weights.detach()  # (B, heads, seq_q, seq_k)

        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_o(out)


# ============================================================================
# Section 3: Positional Encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding. Input/Output: (batch, seq, d_model)"""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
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
# Section 5: Transformer Block (stores attention weights)
# ============================================================================

class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer encoder block that exposes attention weights.

    Input/Output: (batch, seq, d_model)
    Access weights via: block.attention.last_attn_weights
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        h = self.norm1(x)
        x = x + self.drop1(self.attention(h, h, h, mask))
        h = self.norm2(x)
        x = x + self.drop2(self.ff(h))
        return x


# ============================================================================
# Section 6: Attention Probe
# ============================================================================

class AttentionProbe:
    """
    Probes attention layers to extract position-wise attention weights.

    Analyzes how much attention flows from query positions to each document
    in the multi-document context.

    Args:
        num_docs: Number of documents in context.
        doc_len: Tokens per document.
        query_len: Query tokens (at end of sequence).
    """

    def __init__(self, num_docs: int, doc_len: int, query_len: int):
        self.num_docs = num_docs
        self.doc_len = doc_len
        self.query_len = query_len
        self.total_len = num_docs * doc_len + query_len

    def extract_document_attention(self, attn_weights, from_query=True):
        """
        Extract per-document attention from attention weight matrices.

        Args:
            attn_weights: (B, heads, seq, seq) attention matrix from a layer.
            from_query: If True, measure attention FROM query TO docs.
                       If False, measure overall attention TO each doc position.

        Returns:
            (B, num_docs) attention weight per document.
        """
        B = attn_weights.size(0)
        # Average over heads
        attn = attn_weights.mean(dim=1)  # (B, seq, seq)

        if from_query:
            # Attention from query positions to document positions
            query_start = self.num_docs * self.doc_len
            # (B, query_len, doc_area)
            query_to_docs = attn[:, query_start:, :query_start]
            # Average over query positions
            avg_attn = query_to_docs.mean(dim=1)  # (B, doc_area)
        else:
            # Total attention received by each position
            avg_attn = attn[:, :, :self.num_docs * self.doc_len].mean(dim=1)

        # Aggregate per document
        doc_attention = torch.zeros(B, self.num_docs, device=attn_weights.device)
        for d in range(self.num_docs):
            start = d * self.doc_len
            end = start + self.doc_len
            doc_attention[:, d] = avg_attn[:, start:end].sum(dim=-1)

        # Normalize per sample
        total = doc_attention.sum(dim=-1, keepdim=True)
        doc_attention = doc_attention / total.clamp(min=1e-8)

        return doc_attention

    def get_layer_attention(self, model_layers, layer_idx=-1):
        """
        Get stored attention weights from a specific layer.

        Args:
            model_layers: nn.ModuleList of TransformerBlocks.
            layer_idx: Which layer to probe.

        Returns:
            (B, heads, seq, seq) or None if not available.
        """
        layer = model_layers[layer_idx]
        return layer.attention.last_attn_weights


# ============================================================================
# Section 7: Position Weighting Analysis
# ============================================================================

class PositionWeighting:
    """
    Analyzes and quantifies U-shaped position bias.

    Computes statistics on how attention/accuracy varies with document position:
        - Primacy bias (attention to first documents)
        - Recency bias (attention to last documents)
        - Middle deficit (how much the middle is neglected)
    """

    @staticmethod
    def compute_bias_score(position_values):
        """
        Compute U-shape bias score from position-indexed values.

        Score > 0 indicates U-shape (edges > middle).
        Score = 0 indicates uniform distribution.

        Args:
            position_values: (num_positions,) tensor or list of values.

        Returns:
            dict with primacy_bias, recency_bias, middle_deficit, u_score.
        """
        if isinstance(position_values, list):
            values = torch.tensor(position_values, dtype=torch.float)
        else:
            values = position_values.float()

        n = len(values)
        if n < 4:
            return {"u_score": 0.0, "primacy_bias": 0.0,
                    "recency_bias": 0.0, "middle_deficit": 0.0}

        edge_size = max(1, n // 4)
        first_quarter = values[:edge_size].mean().item()
        last_quarter = values[-edge_size:].mean().item()
        middle_half = values[edge_size:-edge_size].mean().item()
        overall_mean = values.mean().item()

        primacy_bias = first_quarter - overall_mean
        recency_bias = last_quarter - overall_mean
        middle_deficit = overall_mean - middle_half
        u_score = (first_quarter + last_quarter) / 2 - middle_half

        return {
            "u_score": u_score,
            "primacy_bias": primacy_bias,
            "recency_bias": recency_bias,
            "middle_deficit": middle_deficit,
            "first_quarter_avg": first_quarter,
            "last_quarter_avg": last_quarter,
            "middle_avg": middle_half,
        }

    @staticmethod
    def expected_uniform(num_positions):
        """Return expected values under uniform attention."""
        return 1.0 / num_positions


# ============================================================================
# Section 8: Document Reorder Strategy
# ============================================================================

class DocumentReorderStrategy:
    """
    Tests different document orderings to measure position bias impact.

    Strategies:
        - relevant_first: Place relevant document at position 0
        - relevant_middle: Place relevant document in the middle
        - relevant_last: Place relevant document at the last position
        - random: Random placement (baseline)

    This directly tests the paper's finding that relevant information
    in the middle leads to worse performance.
    """

    def __init__(self, num_docs: int, doc_len: int, query_len: int, vocab_size: int):
        self.num_docs = num_docs
        self.doc_len = doc_len
        self.query_len = query_len
        self.vocab_size = vocab_size

    def create_context(self, distractor_docs, relevant_doc, query, position):
        """
        Create a multi-document context with relevant doc at specified position.

        Args:
            distractor_docs: (num_docs-1, doc_len) distractor documents.
            relevant_doc: (doc_len,) the document containing the answer.
            query: (query_len,) query tokens.
            position: Integer, where to place the relevant document.

        Returns:
            (total_len,) context with relevant doc at given position.
        """
        docs = []
        distractor_idx = 0
        for i in range(self.num_docs):
            if i == position:
                docs.append(relevant_doc)
            else:
                docs.append(distractor_docs[distractor_idx])
                distractor_idx += 1

        context = torch.cat(docs + [query])
        return context

    def run_position_sweep(self, model, num_samples=100, num_classes=5, seed=42):
        """
        Sweep the relevant document through all positions and measure accuracy.

        Args:
            model: The QA model.
            num_samples: Samples per position.
            num_classes: Answer classes.
            seed: Random seed.

        Returns:
            dict mapping position -> accuracy.
        """
        torch.manual_seed(seed)
        model.eval()
        signal_base = self.vocab_size - num_classes

        position_results = {pos: [] for pos in range(self.num_docs)}

        with torch.no_grad():
            for pos in range(self.num_docs):
                for _ in range(num_samples):
                    # Create sample
                    answer_class = torch.randint(0, num_classes, (1,)).item()
                    signal_token = signal_base + answer_class

                    # Relevant document with answer signal
                    relevant_doc = torch.randint(3, self.vocab_size - num_classes, (self.doc_len,))
                    relevant_doc[0] = signal_token
                    relevant_doc[1] = signal_token
                    relevant_doc[-1] = signal_token

                    # Distractor documents
                    distractors = torch.randint(
                        3, self.vocab_size - num_classes,
                        (self.num_docs - 1, self.doc_len)
                    )

                    # Query with hint
                    query = torch.randint(3, self.vocab_size - num_classes, (self.query_len,))
                    query[0] = 2  # query marker
                    query[1] = signal_token

                    # Build context
                    context = self.create_context(distractors, relevant_doc, query, pos)
                    context = context.unsqueeze(0)  # (1, total_len)

                    # Predict
                    logits = model(context)
                    pred = logits.argmax(dim=-1).item()
                    position_results[pos].append(int(pred == answer_class))

        return {pos: sum(r) / len(r) for pos, r in position_results.items()}


# ============================================================================
# Section 9: Multi-Document QA Model
# ============================================================================

class MultiDocQAModel(nn.Module):
    """
    Multi-document QA model built from scratch with attention probing.

    Architecture:
        Embedding -> Positional Encoding -> N x TransformerBlock -> Pool -> Classify

    All attention weights are accessible via the TransformerBlock attention modules.

    Args:
        vocab_size: Vocabulary size.
        d_model: Model dimension.
        num_heads: Attention heads.
        num_layers: Transformer layers.
        d_ff: Feed-forward dimension.
        num_classes: Answer classes.
        max_len: Maximum context length.
        dropout: Dropout rate.

    Input: (B, total_len) token indices
    Output: (B, num_classes) logits
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 256,
        num_classes: int = 5,
        max_len: int = 1024,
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

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, num_classes),
        )

    def forward(self, x):
        """
        Args:
            x: (B, total_len) token indices.
        Returns:
            (B, num_classes) classification logits.
        """
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)

        for layer in self.layers:
            h = layer(h)

        h = self.final_norm(h)
        pooled = h.mean(dim=1)  # Mean pool
        return self.classifier(pooled)


# ============================================================================
# Section 10: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify MultiDocQAModel and analysis tools work correctly.

    Checks:
        1. Model output shape
        2. Attention weight shapes and properties
        3. AttentionProbe extracts correct document-level attention
        4. Model can overfit tiny dataset
        5. PositionWeighting detects synthetic U-shape
    """
    print("=" * 60)
    print("Verification: Lost in the Middle (From Scratch)")
    print("=" * 60)

    vocab_size = 50
    d_model = 64
    num_docs = 6
    doc_len = 8
    query_len = 4
    num_classes = 5
    batch_size = 4
    total_len = num_docs * doc_len + query_len

    model = MultiDocQAModel(
        vocab_size=vocab_size, d_model=d_model, num_heads=4,
        num_layers=2, d_ff=128, num_classes=num_classes,
        max_len=total_len + 8, dropout=0.0
    )

    # Test 1: Output shape
    x = torch.randint(0, vocab_size, (batch_size, total_len))
    model.eval()
    logits = model(x)
    assert logits.shape == (batch_size, num_classes)
    print(f"[PASS] Output shape: {logits.shape}")

    # Test 2: Attention weight shapes
    for i, layer in enumerate(model.layers):
        weights = layer.attention.last_attn_weights
        assert weights is not None, f"Layer {i} has no attention weights"
        assert weights.shape == (batch_size, 4, total_len, total_len)
    print(f"[PASS] Attention weights shape: {weights.shape}")

    # Test 3: AttentionProbe
    probe = AttentionProbe(num_docs, doc_len, query_len)
    last_layer_weights = model.layers[-1].attention.last_attn_weights
    doc_attn = probe.extract_document_attention(last_layer_weights, from_query=True)
    assert doc_attn.shape == (batch_size, num_docs)
    assert torch.allclose(doc_attn.sum(dim=-1), torch.ones(batch_size), atol=1e-4)
    print(f"[PASS] Document attention shape: {doc_attn.shape}, sums to 1")

    # Test 4: Overfit
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    labels = torch.randint(0, num_classes, (batch_size,))

    initial_loss = None
    for step in range(100):
        logits = model(x)
        loss = F.cross_entropy(logits, labels)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.5, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 5: PositionWeighting with synthetic U-shape
    synthetic_u = [0.8, 0.6, 0.4, 0.3, 0.3, 0.3, 0.4, 0.6, 0.7, 0.9]
    bias = PositionWeighting.compute_bias_score(synthetic_u)
    assert bias["u_score"] > 0, f"Should detect U-shape, got score {bias['u_score']}"
    print(f"[PASS] U-shape detection: score={bias['u_score']:.3f} > 0")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 11: Demo
# ============================================================================

def demo():
    """
    Train multi-doc QA model and demonstrate position bias analysis.

    Shows the U-shaped accuracy pattern and analyzes attention distributions.
    """
    from core import set_seed
    set_seed(42)

    print("\n" + "=" * 60)
    print("Paper 30: Lost in the Middle (Version B - From Scratch)")
    print("=" * 60)

    # Configuration
    vocab_size = 100
    d_model = 128
    num_docs = 10
    doc_len = 12
    query_len = 4
    num_classes = 5
    batch_size = 32
    num_train = 1000
    num_epochs = 30

    total_len = num_docs * doc_len + query_len
    signal_base = vocab_size - num_classes

    print(f"\nSetup: {num_docs} docs x {doc_len} tokens + {query_len} query = {total_len} total")

    # Generate training data (gold doc cycles through positions)
    torch.manual_seed(42)
    train_ctx = torch.randint(3, vocab_size - num_classes, (num_train, total_len))
    train_labels = torch.randint(0, num_classes, (num_train,))
    train_positions = torch.zeros(num_train, dtype=torch.long)

    for i in range(num_train):
        gold_pos = i % num_docs
        train_positions[i] = gold_pos
        answer_class = train_labels[i].item()
        signal_token = signal_base + answer_class

        # Insert signal in gold document
        doc_start = gold_pos * doc_len
        train_ctx[i, doc_start] = signal_token
        train_ctx[i, doc_start + 1] = signal_token
        train_ctx[i, doc_start + doc_len - 1] = signal_token

        # Query hint
        query_start = num_docs * doc_len
        train_ctx[i, query_start] = 2
        train_ctx[i, query_start + 1] = signal_token

    # Create model
    model = MultiDocQAModel(
        vocab_size=vocab_size, d_model=d_model, num_heads=4,
        num_layers=3, d_ff=256, num_classes=num_classes,
        max_len=total_len + 8, dropout=0.1
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        perm = torch.randperm(num_train)

        for start_idx in range(0, num_train, batch_size):
            idx = perm[start_idx:start_idx + batch_size]
            batch_ctx = train_ctx[idx]
            batch_labels = train_labels[idx]

            logits = model(batch_ctx)
            loss = F.cross_entropy(logits, batch_labels)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            correct += (logits.argmax(-1) == batch_labels).sum().item()
            total += len(idx)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            acc = correct / total
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {epoch_loss / (num_train // batch_size):.4f} | Acc: {acc:.3f}")

    # =========================================================================
    # Position Bias Analysis
    # =========================================================================
    print("\n" + "-" * 60)
    print("Position Bias Analysis (Document Reorder Sweep)")
    print("-" * 60)

    strategy = DocumentReorderStrategy(num_docs, doc_len, query_len, vocab_size)
    position_accuracy = strategy.run_position_sweep(
        model, num_samples=80, num_classes=num_classes, seed=99
    )

    print(f"\nAccuracy by relevant document position:")
    accs_list = []
    for pos in range(num_docs):
        acc = position_accuracy[pos]
        accs_list.append(acc)
        bar = "#" * int(acc * 40)
        print(f"  Position {pos:2d}: {acc:.3f} |{bar}")

    # U-shape analysis
    bias = PositionWeighting.compute_bias_score(accs_list)
    print(f"\nPosition Bias Metrics:")
    print(f"  Primacy bias (first quarter - mean): {bias['primacy_bias']:.3f}")
    print(f"  Recency bias (last quarter - mean):  {bias['recency_bias']:.3f}")
    print(f"  Middle deficit (mean - middle):      {bias['middle_deficit']:.3f}")
    print(f"  U-score (edges avg - middle avg):    {bias['u_score']:.3f}")
    print(f"  U-shaped pattern: {'Yes' if bias['u_score'] > 0 else 'No'}")

    # =========================================================================
    # Attention Pattern Analysis
    # =========================================================================
    print("\n" + "-" * 60)
    print("Attention Pattern Analysis")
    print("-" * 60)

    probe = AttentionProbe(num_docs, doc_len, query_len)
    model.eval()

    # Run a batch through and analyze attention
    with torch.no_grad():
        sample_ctx = train_ctx[:32]
        _ = model(sample_ctx)

        # Analyze each layer
        for layer_idx in range(len(model.layers)):
            weights = model.layers[layer_idx].attention.last_attn_weights
            doc_attn = probe.extract_document_attention(weights, from_query=True)
            avg_doc_attn = doc_attn.mean(dim=0)  # (num_docs,)

            attn_bias = PositionWeighting.compute_bias_score(avg_doc_attn.tolist())
            print(f"\n  Layer {layer_idx} attention U-score: {attn_bias['u_score']:.4f}")
            for d in range(num_docs):
                bar = "#" * int(avg_doc_attn[d].item() * 100)
                print(f"    Doc {d:2d}: {avg_doc_attn[d].item():.4f} |{bar}")

    print("\nDone!")


if __name__ == "__main__":
    verify_equivalence()
    demo()
