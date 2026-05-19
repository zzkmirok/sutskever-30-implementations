"""
Paper 29: Retrieval-Augmented Generation (RAG)
Version A: High-Level PyTorch Implementation

Implements the RAG pipeline combining retrieval with generation:
    - Retriever: Dual-encoder that scores passages (from paper 28 pattern)
    - Generator: Transformer decoder conditioned on retrieved passages
    - RAGModel: retriever scores passages, generator produces output from top-k

Architecture:
    Query -> Retriever -> top-k passages (scored)
    Query + top-k passages -> Generator -> output tokens

    At training time, we marginalize over retrieved documents:
        P(y|x) = sum_z P(z|x) * P(y|x,z)
    where z are retrieved passages, x is the query, y is the output.

Key Insight:
    RAG combines the parametric knowledge of a language model with the
    non-parametric knowledge stored in a retrieval index. This allows the
    model to access factual information without memorizing everything.

Input: query tokens (B, seq_q), passage bank (num_passages, seq_p)
Output: generated token logits (B, output_len, vocab_size)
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
# Section 2: Retriever (Dual-Encoder)
# ============================================================================

class Retriever(nn.Module):
    """
    Dual-encoder retriever that computes query-passage similarity scores.

    Uses nn.TransformerEncoder for both query and passage encoding.
    Returns top-k passage indices and their probability scores.

    Args:
        vocab_size: Vocabulary size.
        d_model: Embedding dimension.
        num_heads: Attention heads.
        num_layers: Transformer layers per encoder.
        d_ff: Feed-forward dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.

    Query input: (B, seq_q) token indices
    Passage bank: (num_passages, seq_p) token indices
    Output: scores (B, num_passages), indices (B, k)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 512,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Shared embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Separate encoders for query and passage
        q_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.query_encoder = nn.TransformerEncoder(q_layer, num_layers=num_layers)

        p_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.passage_encoder = nn.TransformerEncoder(p_layer, num_layers=num_layers)

        self.query_proj = nn.Linear(d_model, d_model)
        self.passage_proj = nn.Linear(d_model, d_model)

    def encode(self, tokens, encoder, proj):
        """Encode tokens to normalized vectors using given encoder."""
        h = self.embedding(tokens) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        h = encoder(h)
        cls = h[:, 0]  # CLS pooling
        return F.normalize(proj(cls), p=2, dim=-1)

    def encode_query(self, query_tokens):
        """(B, seq_q) -> (B, d_model) normalized query vectors."""
        return self.encode(query_tokens, self.query_encoder, self.query_proj)

    def encode_passages(self, passage_tokens):
        """(N, seq_p) -> (N, d_model) normalized passage vectors."""
        return self.encode(passage_tokens, self.passage_encoder, self.passage_proj)

    def forward(self, query_tokens, passage_tokens, top_k=3):
        """
        Retrieve top-k passages for each query.

        Args:
            query_tokens: (B, seq_q)
            passage_tokens: (N, seq_p) passage bank
            top_k: Number of passages to retrieve.

        Returns:
            scores: (B, top_k) retrieval probabilities (softmax over similarities)
            indices: (B, top_k) indices into passage bank
        """
        q_vecs = self.encode_query(query_tokens)        # (B, d)
        p_vecs = self.encode_passages(passage_tokens)   # (N, d)

        # Similarity scores
        sim = torch.matmul(q_vecs, p_vecs.t())  # (B, N)

        # Top-k selection
        top_scores, top_indices = sim.topk(top_k, dim=1)  # (B, k)

        # Convert to probabilities
        probs = F.softmax(top_scores, dim=-1)  # (B, k)

        return probs, top_indices


# ============================================================================
# Section 3: Generator (Conditioned Transformer Decoder)
# ============================================================================

class Generator(nn.Module):
    """
    Transformer decoder conditioned on retrieved passages.

    Takes a query concatenated with a retrieved passage as context,
    and generates output tokens autoregressively.

    Architecture:
        [query_tokens; passage_tokens] -> Embedding -> TransformerDecoder -> Logits

    Args:
        vocab_size: Vocabulary size.
        d_model: Model dimension.
        num_heads: Attention heads.
        num_layers: Decoder layers.
        d_ff: Feed-forward dimension.
        max_len: Max context + output length.
        dropout: Dropout rate.

    Input: context (B, context_len), output_tokens (B, out_len)
    Output: logits (B, out_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Encoder processes the context (query + passage)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Decoder generates output conditioned on context
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, context_tokens, output_tokens):
        """
        Generate output conditioned on context.

        Args:
            context_tokens: (B, context_len) concatenated query + passage tokens.
            output_tokens: (B, out_len) target tokens (teacher forcing).

        Returns:
            (B, out_len, vocab_size) logits for each output position.
        """
        # Encode context
        ctx = self.embedding(context_tokens) * math.sqrt(self.d_model)
        ctx = self.pos_encoding(ctx)
        memory = self.context_encoder(ctx)

        # Decode output with causal mask
        out_len = output_tokens.size(1)
        tgt = self.embedding(output_tokens) * math.sqrt(self.d_model)
        tgt = self.pos_encoding(tgt)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            out_len, device=output_tokens.device
        )
        decoded = self.decoder(tgt, memory, tgt_mask=causal_mask, tgt_is_causal=True)

        return self.output_proj(decoded)


# ============================================================================
# Section 4: RAG Model (Retriever + Generator)
# ============================================================================

class RAGModel(nn.Module):
    """
    Retrieval-Augmented Generation combining retriever and generator.

    Pipeline:
        1. Retriever scores all passages for the query -> top-k
        2. For each of top-k passages, generator produces output logits
        3. Final logits = weighted sum of per-passage logits (marginalization)

    Args:
        vocab_size: Vocabulary size.
        d_model: Hidden dimension.
        num_heads: Attention heads.
        num_ret_layers: Retriever transformer layers.
        num_gen_layers: Generator transformer layers.
        d_ff: Feed-forward dimension.
        max_len: Max sequence length.
        top_k: Number of passages to retrieve.
        dropout: Dropout rate.

    Input: query (B, seq_q), passages (N, seq_p), output_tokens (B, out_len)
    Output: logits (B, out_len, vocab_size) marginalized over top-k passages
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_ret_layers: int = 2,
        num_gen_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 256,
        top_k: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.top_k = top_k
        self.vocab_size = vocab_size

        self.retriever = Retriever(
            vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
            num_layers=num_ret_layers, d_ff=d_ff, max_len=max_len, dropout=dropout
        )
        self.generator = Generator(
            vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
            num_layers=num_gen_layers, d_ff=d_ff, max_len=max_len, dropout=dropout
        )

    def forward(self, query_tokens, passage_bank, output_tokens):
        """
        RAG forward pass with marginalization over retrieved documents.

        Args:
            query_tokens: (B, seq_q) query token indices.
            passage_bank: (N, seq_p) all available passages.
            output_tokens: (B, out_len) target output tokens.

        Returns:
            (B, out_len, vocab_size) marginalized logits.
        """
        B = query_tokens.size(0)

        # Step 1: Retrieve top-k passages
        probs, indices = self.retriever(query_tokens, passage_bank, self.top_k)
        # probs: (B, k), indices: (B, k)

        # Step 2: For each passage, generate conditioned output
        all_logits = []
        for k_idx in range(self.top_k):
            # Get the k-th retrieved passage for each query
            passage_idx = indices[:, k_idx]  # (B,)
            retrieved_passage = passage_bank[passage_idx]  # (B, seq_p)

            # Concatenate query + passage as context
            context = torch.cat([query_tokens, retrieved_passage], dim=1)  # (B, seq_q+seq_p)

            # Generate
            logits_k = self.generator(context, output_tokens)  # (B, out_len, V)
            all_logits.append(logits_k)

        # Step 3: Marginalize - weighted sum of logits
        # Stack: (B, k, out_len, V)
        stacked_logits = torch.stack(all_logits, dim=1)
        # Weight by retrieval probabilities: (B, k, 1, 1)
        weights = probs.unsqueeze(-1).unsqueeze(-1)
        # Weighted sum over k: (B, out_len, V)
        marginalized = (stacked_logits * weights).sum(dim=1)

        return marginalized


# ============================================================================
# Section 5: Demo - Knowledge-Lookup QA
# ============================================================================

def demo():
    """
    Train RAG on synthetic knowledge-lookup QA.

    Creates a knowledge base of "facts" (token sequences) and trains the model
    to retrieve the relevant fact and generate the answer.
    """
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Paper 29: Retrieval-Augmented Generation (Version A - High Level)")
    print("=" * 60)

    # Configuration
    vocab_size = 80
    d_model = 128
    seq_q = 8       # query length
    seq_p = 16      # passage length
    seq_out = 6     # output (answer) length
    num_passages = 50
    num_samples = 400
    batch_size = 16
    num_epochs = 25
    top_k = 3

    # Generate synthetic knowledge base
    # Each passage encodes a "fact": passage[0:4] is the key, passage[4:10] is the value
    torch.manual_seed(42)
    passage_bank = torch.randint(3, vocab_size, (num_passages, seq_p))

    # Generate QA pairs: query contains a key, answer is the corresponding value
    queries = torch.randint(3, vocab_size, (num_samples, seq_q))
    answers = torch.randint(3, vocab_size, (num_samples, seq_out))
    gold_passage_idx = torch.randint(0, num_passages, (num_samples,))

    # Make queries share tokens with their gold passage (simulate matching)
    for i in range(num_samples):
        pidx = gold_passage_idx[i].item()
        # Query contains key from gold passage
        key_len = min(4, seq_q)
        queries[i, :key_len] = passage_bank[pidx, :key_len]
        # Answer is derived from passage value
        val_len = min(seq_out, seq_p - 4)
        answers[i, :val_len] = passage_bank[pidx, 4:4 + val_len]

    # Add CLS tokens
    cls = torch.ones(num_samples, 1, dtype=torch.long)
    queries = torch.cat([cls, queries[:, :-1]], dim=1)

    cls_p = torch.ones(num_passages, 1, dtype=torch.long)
    passage_bank = torch.cat([cls_p, passage_bank[:, :-1]], dim=1)

    # Create model
    model = RAGModel(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=4,
        num_ret_layers=2,
        num_gen_layers=2,
        d_ff=256,
        max_len=seq_q + seq_p + seq_out + 16,
        top_k=top_k,
        dropout=0.1,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Passage bank size: {num_passages}")
    print(f"Top-k retrieval: {top_k}")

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

            # RAG forward: retrieve + generate
            logits = model(batch_q, passage_bank, batch_ans)

            # Cross-entropy loss on generated output
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                batch_ans.reshape(-1),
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

    # Evaluation: check retrieval accuracy and generation quality
    model.eval()
    with torch.no_grad():
        eval_size = min(50, num_samples)
        eval_q = queries[:eval_size]
        eval_ans = answers[:eval_size]
        eval_gold = gold_passage_idx[:eval_size]

        # Check retrieval accuracy
        probs, indices = model.retriever(eval_q, passage_bank, top_k)
        retrieval_hits = (indices == eval_gold.unsqueeze(1)).any(dim=1)
        ret_acc = retrieval_hits.float().mean().item()
        print(f"\nRetrieval accuracy (gold in top-{top_k}): {ret_acc:.4f}")

        # Check generation accuracy
        logits = model(eval_q, passage_bank, eval_ans)
        preds = logits.argmax(dim=-1)
        gen_acc = (preds == eval_ans).float().mean().item()
        print(f"Generation token accuracy: {gen_acc:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    demo()
