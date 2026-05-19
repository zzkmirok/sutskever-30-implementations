"""
Paper 30: Lost in the Middle - How Language Models Use Long Contexts
Version A: High-Level PyTorch Implementation

Implements a position-bias analysis framework that demonstrates the key finding:
language models are better at using information at the beginning and end of long
contexts, with performance degrading for information in the middle (U-shaped curve).

Architecture:
    - PositionBiasAnalyzer: measures attention to different document positions
    - MultiDocTransformer: Transformer that processes multi-document context
    - Metrics: accuracy vs relevant-doc position, attention distribution analysis

Key Insight:
    The paper shows that LMs exhibit a "U-shaped" attention pattern: they attend
    most strongly to documents at the beginning (primacy bias) and end (recency bias)
    of the context, with documents in the middle receiving less attention.

Input: multi-document context (B, num_docs * doc_len) with one relevant doc
Output: answer logits + position-wise attention analysis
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
# Section 2: Multi-Document Transformer with Attention Hooks
# ============================================================================

class MultiDocTransformer(nn.Module):
    """
    Transformer model that processes multi-document context and answers questions.

    Designed to analyze position bias: feeds concatenated documents + query,
    produces an answer, and exposes attention weights for analysis.

    Architecture:
        [doc_1; doc_2; ...; doc_N; query] -> TransformerEncoder -> Linear -> answer

    The model registers hooks on attention layers to capture attention patterns,
    enabling analysis of where the model "looks" in the context.

    Args:
        vocab_size: Vocabulary size.
        d_model: Model dimension.
        num_heads: Attention heads per layer.
        num_layers: Number of transformer layers.
        d_ff: Feed-forward dimension.
        num_classes: Number of answer classes (or vocab for generation).
        max_len: Maximum total context length.
        dropout: Dropout rate.

    Input: (B, total_seq_len) token indices
    Output: (B, num_classes) logits, attention_weights stored internally
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        num_classes: int = 10,
        max_len: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers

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

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, num_classes),
        )

        # Storage for attention weights (populated by hooks)
        self.attention_weights = []
        self._register_hooks()

    def _register_hooks(self):
        """Register forward hooks on attention layers to capture weights."""
        self._hooks = []
        for i, layer in enumerate(self.transformer.layers):
            hook = layer.self_attn.register_forward_hook(self._attention_hook)
            self._hooks.append(hook)

    def _attention_hook(self, module, input_args, output):
        """Hook that captures attention weights from MultiheadAttention."""
        # nn.MultiheadAttention returns (attn_output, attn_weights)
        # But weights are only returned if need_weights=True (default)
        if isinstance(output, tuple) and len(output) == 2:
            attn_weights = output[1]
            if attn_weights is not None:
                self.attention_weights.append(attn_weights.detach())

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (B, total_seq_len) token indices.
        Returns:
            (B, num_classes) classification logits.
        """
        self.attention_weights = []  # Reset

        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        h = self.transformer(h)

        # Pool: mean over sequence positions
        pooled = h.mean(dim=1)
        return self.classifier(pooled)


# ============================================================================
# Section 3: Position Bias Analyzer
# ============================================================================

class PositionBiasAnalyzer:
    """
    Analyzes position bias in attention patterns over multi-document contexts.

    Measures:
        1. Attention distribution across document positions
        2. Accuracy as a function of where the relevant document is placed
        3. U-shaped bias pattern detection

    Usage:
        analyzer = PositionBiasAnalyzer(num_docs=10, doc_len=20)
        results = analyzer.run_analysis(model, data)
    """

    def __init__(self, num_docs: int, doc_len: int, query_len: int = 5):
        """
        Args:
            num_docs: Number of documents in context.
            doc_len: Tokens per document.
            query_len: Tokens in query (appended at end).
        """
        self.num_docs = num_docs
        self.doc_len = doc_len
        self.query_len = query_len
        self.total_len = num_docs * doc_len + query_len

    def compute_position_attention(self, attention_weights, layer_idx=-1):
        """
        Compute average attention from query positions to each document position.

        Args:
            attention_weights: list of (B, seq, seq) attention matrices per layer.
            layer_idx: Which layer to analyze (-1 for last).

        Returns:
            (num_docs,) average attention weight per document position.
        """
        if not attention_weights:
            return torch.zeros(self.num_docs)

        # Get attention from specified layer
        attn = attention_weights[layer_idx]  # (B, total_len, total_len)
        if attn.dim() == 4:
            attn = attn.mean(dim=1)  # Average over heads

        # Query positions are at the end
        query_start = self.num_docs * self.doc_len
        query_attn = attn[:, query_start:, :query_start]  # (B, query_len, doc_area)

        # Average attention over batch and query positions
        avg_attn = query_attn.mean(dim=(0, 1))  # (doc_area,)

        # Group by document
        doc_attention = torch.zeros(self.num_docs)
        for d in range(self.num_docs):
            start = d * self.doc_len
            end = start + self.doc_len
            if end <= avg_attn.size(0):
                doc_attention[d] = avg_attn[start:end].sum().item()

        # Normalize
        total = doc_attention.sum()
        if total > 0:
            doc_attention = doc_attention / total

        return doc_attention

    def measure_accuracy_by_position(self, model, contexts, labels, gold_positions):
        """
        Measure answer accuracy as a function of relevant document position.

        Args:
            model: The MultiDocTransformer model.
            contexts: (num_samples, total_len) token sequences.
            labels: (num_samples,) correct answer indices.
            gold_positions: (num_samples,) position of relevant doc (0-indexed).

        Returns:
            dict mapping position -> accuracy.
        """
        model.eval()
        position_correct = {i: [] for i in range(self.num_docs)}

        with torch.no_grad():
            logits = model(contexts)
            preds = logits.argmax(dim=-1)
            correct = (preds == labels)

            for i in range(len(gold_positions)):
                pos = gold_positions[i].item()
                position_correct[pos].append(correct[i].item())

        position_accuracy = {}
        for pos, results in position_correct.items():
            if results:
                position_accuracy[pos] = sum(results) / len(results)
            else:
                position_accuracy[pos] = 0.0

        return position_accuracy

    def detect_u_shape(self, position_accuracy):
        """
        Detect if accuracy shows U-shaped pattern (high at edges, low in middle).

        Returns:
            dict with edge_avg, middle_avg, and is_u_shaped flag.
        """
        positions = sorted(position_accuracy.keys())
        if len(positions) < 4:
            return {"is_u_shaped": False, "edge_avg": 0, "middle_avg": 0}

        n = len(positions)
        edge_size = max(1, n // 4)

        edge_positions = positions[:edge_size] + positions[-edge_size:]
        middle_positions = positions[edge_size:-edge_size]

        edge_accs = [position_accuracy[p] for p in edge_positions if p in position_accuracy]
        middle_accs = [position_accuracy[p] for p in middle_positions if p in position_accuracy]

        edge_avg = sum(edge_accs) / max(len(edge_accs), 1)
        middle_avg = sum(middle_accs) / max(len(middle_accs), 1)

        return {
            "is_u_shaped": edge_avg > middle_avg,
            "edge_avg": edge_avg,
            "middle_avg": middle_avg,
            "difference": edge_avg - middle_avg,
        }


# ============================================================================
# Section 4: Synthetic Data Generator
# ============================================================================

def generate_multi_doc_qa(
    num_samples: int,
    num_docs: int,
    doc_len: int,
    query_len: int,
    vocab_size: int,
    num_classes: int,
    seed: int = 42,
):
    """
    Generate synthetic multi-document QA data.

    Each sample has:
        - num_docs documents (random tokens)
        - One document contains the "answer signal" (special token pattern)
        - A query appended at the end
        - The answer class is derived from the signal in the gold document

    The gold document position varies across samples to test position bias.

    Args:
        num_samples: Number of examples.
        num_docs: Documents per example.
        doc_len: Tokens per document.
        query_len: Query length.
        vocab_size: Vocabulary size.
        num_classes: Number of answer categories.
        seed: Random seed.

    Returns:
        contexts: (num_samples, num_docs*doc_len + query_len)
        labels: (num_samples,) answer class
        gold_positions: (num_samples,) position of relevant document
    """
    torch.manual_seed(seed)
    total_len = num_docs * doc_len + query_len

    contexts = torch.randint(3, vocab_size, (num_samples, total_len))
    labels = torch.randint(0, num_classes, (num_samples,))
    gold_positions = torch.zeros(num_samples, dtype=torch.long)

    # Special signal tokens that encode the answer
    signal_base = vocab_size - num_classes  # Use high vocab indices as signals

    for i in range(num_samples):
        # Randomly place the gold document
        gold_pos = i % num_docs  # Cycle through positions
        gold_positions[i] = gold_pos

        # Insert answer signal into the gold document
        answer_class = labels[i].item()
        doc_start = gold_pos * doc_len

        # Signal pattern: repeated signal token at specific positions in the doc
        signal_token = signal_base + answer_class
        # Place signal at beginning and end of gold document (make it learnable)
        contexts[i, doc_start] = signal_token
        contexts[i, doc_start + 1] = signal_token
        contexts[i, doc_start + doc_len - 1] = signal_token

        # Also put a hint in the query pointing to the signal
        query_start = num_docs * doc_len
        contexts[i, query_start] = 2  # Query marker
        contexts[i, query_start + 1] = signal_token  # Hint

    return contexts, labels, gold_positions


# ============================================================================
# Section 5: Demo - Position Bias Analysis
# ============================================================================

def demo():
    """
    Train a multi-document QA model and analyze position bias.

    Shows that the model develops position-dependent accuracy patterns
    similar to the "lost in the middle" phenomenon.
    """
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Paper 30: Lost in the Middle (Version A - High Level)")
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
    num_test = 200
    num_epochs = 30

    total_len = num_docs * doc_len + query_len

    # Generate data
    train_ctx, train_labels, train_pos = generate_multi_doc_qa(
        num_train, num_docs, doc_len, query_len, vocab_size, num_classes, seed=42
    )
    test_ctx, test_labels, test_pos = generate_multi_doc_qa(
        num_test, num_docs, doc_len, query_len, vocab_size, num_classes, seed=123
    )

    print(f"\nContext structure: {num_docs} docs x {doc_len} tokens + {query_len} query = {total_len} total")
    print(f"Classes: {num_classes}, Vocab: {vocab_size}")
    print(f"Training samples: {num_train}, Test: {num_test}")

    # Create model
    model = MultiDocTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=4,
        num_layers=3,
        d_ff=256,
        num_classes=num_classes,
        max_len=total_len + 16,
        dropout=0.1,
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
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
            num_batches += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_loss = epoch_loss / num_batches
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | Loss: {avg_loss:.4f}")

    # Analysis: Position Bias
    print("\n" + "-" * 60)
    print("Position Bias Analysis")
    print("-" * 60)

    analyzer = PositionBiasAnalyzer(num_docs, doc_len, query_len)

    # Measure accuracy by position
    position_accuracy = analyzer.measure_accuracy_by_position(
        model, test_ctx, test_labels, test_pos
    )

    print(f"\nAccuracy by document position:")
    for pos in range(num_docs):
        acc = position_accuracy.get(pos, 0.0)
        bar = "#" * int(acc * 40)
        print(f"  Position {pos:2d}: {acc:.3f} |{bar}")

    # Detect U-shape
    u_shape = analyzer.detect_u_shape(position_accuracy)
    print(f"\nU-shape analysis:")
    print(f"  Edge average accuracy: {u_shape['edge_avg']:.3f}")
    print(f"  Middle average accuracy: {u_shape['middle_avg']:.3f}")
    print(f"  Difference (edge - middle): {u_shape['difference']:.3f}")
    print(f"  U-shaped pattern detected: {u_shape['is_u_shaped']}")

    # Overall test accuracy
    model.eval()
    with torch.no_grad():
        test_logits = model(test_ctx)
        test_preds = test_logits.argmax(dim=-1)
        overall_acc = (test_preds == test_labels).float().mean().item()
        print(f"\nOverall test accuracy: {overall_acc:.3f}")

    print("\nDone!")


if __name__ == "__main__":
    demo()
