"""
Paper 14: Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau Attention)
Version B: From-Scratch PyTorch Implementation

Builds the complete attention-based encoder-decoder from fundamental layers:
    1. GRUCellScratch — GRU gate logic from nn.Linear
    2. BidirectionalEncoder — manual forward/backward pass
    3. AdditiveAttention — the Bahdanau score function
    4. AttentionDecoderScratch — step-by-step decoding with attention
    5. Seq2SeqAttentionScratch — full model
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: GRU Cell (from scratch)
# ============================================================================

class GRUCellScratch(nn.Module):
    """
    GRU cell built from linear layers.

    Gate equations:
        r_t = sigmoid(W_r * [h_{t-1}, x_t])    — reset gate
        z_t = sigmoid(W_z * [h_{t-1}, x_t])    — update gate
        n_t = tanh(W_n * [r_t * h_{t-1}, x_t]) — candidate hidden state
        h_t = (1 - z_t) * h_{t-1} + z_t * n_t  — new hidden state

    Args:
        input_size: Input feature dimension.
        hidden_size: Hidden state dimension.

    Input: x (B, input_size), h_prev (B, hidden_size)
    Output: h_next (B, hidden_size)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_r = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_n = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([x, h_prev], dim=1)

        r = torch.sigmoid(self.W_r(combined))          # Reset gate
        z = torch.sigmoid(self.W_z(combined))          # Update gate

        # Candidate uses reset-gated hidden state
        combined_reset = torch.cat([x, r * h_prev], dim=1)
        n = torch.tanh(self.W_n(combined_reset))       # Candidate

        h_next = (1 - z) * h_prev + z * n             # Interpolate
        return h_next


# ============================================================================
# Section 2: Bidirectional Encoder (from scratch)
# ============================================================================

class BidirectionalEncoderScratch(nn.Module):
    """
    Bidirectional encoder using from-scratch GRU cells.

    Runs a forward GRU cell left-to-right and a backward GRU cell right-to-left,
    concatenating their outputs at each position to form annotations.

    Args:
        vocab_size: Source vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: Per-direction hidden size (annotations are 2*hidden_size).

    Input: src (B, src_len) token indices
    Output: annotations (B, src_len, 2*hidden_size), hidden (1, B, hidden_size)
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_size: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.forward_cell = GRUCellScratch(embedding_dim, hidden_size)
        self.backward_cell = GRUCellScratch(embedding_dim, hidden_size)
        # Project bidirectional state to decoder-compatible size
        self.bridge = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = src.shape
        device = src.device

        embedded = self.embedding(src)  # (B, seq_len, emb_dim)

        # Forward pass
        h_fwd = torch.zeros(batch_size, self.hidden_size, device=device)
        fwd_outputs = []
        for t in range(seq_len):
            h_fwd = self.forward_cell(embedded[:, t], h_fwd)
            fwd_outputs.append(h_fwd)

        # Backward pass
        h_bwd = torch.zeros(batch_size, self.hidden_size, device=device)
        bwd_outputs = []
        for t in range(seq_len - 1, -1, -1):
            h_bwd = self.backward_cell(embedded[:, t], h_bwd)
            bwd_outputs.insert(0, h_bwd)

        # Concatenate forward and backward at each position
        fwd_stack = torch.stack(fwd_outputs, dim=1)  # (B, seq_len, hidden)
        bwd_stack = torch.stack(bwd_outputs, dim=1)  # (B, seq_len, hidden)
        annotations = torch.cat([fwd_stack, bwd_stack], dim=2)  # (B, seq_len, 2*hidden)

        # Bridge: combine final states for decoder initialization
        final_combined = torch.cat([h_fwd, bwd_outputs[0]], dim=1)  # (B, 2*hidden)
        hidden = torch.tanh(self.bridge(final_combined)).unsqueeze(0)  # (1, B, hidden)

        return annotations, hidden


# ============================================================================
# Section 3: Additive (Bahdanau) Attention (from scratch)
# ============================================================================

class AdditiveAttention(nn.Module):
    """
    Bahdanau's additive attention mechanism built from linear layers.

    Score function:
        e_ij = v^T * tanh(W_s * s_{i-1} + W_h * h_j)

    Where s is the decoder state and h_j are encoder annotations.
    This is called "additive" because it combines features via addition
    before the nonlinearity (vs. dot-product which uses multiplication).

    Args:
        decoder_size: Decoder hidden state dimension.
        annotation_size: Encoder annotation dimension (2*enc_hidden).
        attention_size: Internal attention computation dimension.

    Input:
        decoder_hidden: (B, decoder_size) current decoder state
        annotations: (B, src_len, annotation_size) encoder outputs
    Output:
        context: (B, annotation_size) attended context vector
        weights: (B, src_len) attention distribution
    """

    def __init__(self, decoder_size: int, annotation_size: int, attention_size: int = 128):
        super().__init__()
        self.W_s = nn.Linear(decoder_size, attention_size, bias=False)
        self.W_h = nn.Linear(annotation_size, attention_size, bias=False)
        self.v = nn.Linear(attention_size, 1, bias=False)

    def forward(self, decoder_hidden: torch.Tensor,
                annotations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Project decoder state: (B, attention_size) -> (B, 1, attention_size)
        query = self.W_s(decoder_hidden).unsqueeze(1)

        # Project all annotations: (B, src_len, attention_size)
        keys = self.W_h(annotations)

        # Compute alignment scores
        energy = torch.tanh(query + keys)  # Broadcasting: (B, src_len, attention_size)
        scores = self.v(energy).squeeze(-1)  # (B, src_len)

        # Softmax to get attention distribution
        weights = F.softmax(scores, dim=-1)

        # Context: weighted sum of annotations
        context = torch.bmm(weights.unsqueeze(1), annotations).squeeze(1)

        return context, weights


# ============================================================================
# Section 4: Attention Decoder (from scratch)
# ============================================================================

class AttentionDecoderScratch(nn.Module):
    """
    Decoder with Bahdanau attention, using from-scratch GRU cell.

    At each step:
        1. Attend to encoder annotations using previous hidden state
        2. Concatenate context with current token embedding
        3. Update hidden state via GRU cell
        4. Produce output prediction from hidden + context + embedding

    Args:
        vocab_size: Target vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: Decoder hidden size.
        annotation_size: Encoder annotation size.
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_size: int = 256, annotation_size: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.attention = AdditiveAttention(hidden_size, annotation_size)
        self.gru_cell = GRUCellScratch(embedding_dim + annotation_size, hidden_size)
        self.output_proj = nn.Linear(hidden_size + annotation_size + embedding_dim, vocab_size)

    def forward(self, token: torch.Tensor, hidden: torch.Tensor,
                annotations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One decoding step.

        Args:
            token: (B,) current input token.
            hidden: (1, B, hidden_size) previous hidden state.
            annotations: (B, src_len, annotation_size) encoder outputs.

        Returns:
            prediction: (B, vocab_size) output logits.
            new_hidden: (1, B, hidden_size) updated hidden state.
            attn_weights: (B, src_len) attention distribution.
        """
        embedded = self.embedding(token)  # (B, emb_dim)
        h = hidden.squeeze(0)  # (B, hidden_size)

        # Step 1: Compute attention
        context, attn_weights = self.attention(h, annotations)

        # Step 2: GRU update with embedded + context as input
        gru_input = torch.cat([embedded, context], dim=1)  # (B, emb+ann)
        h_new = self.gru_cell(gru_input, h)  # (B, hidden_size)

        # Step 3: Predict output
        prediction = self.output_proj(torch.cat([h_new, context, embedded], dim=1))

        return prediction, h_new.unsqueeze(0), attn_weights


# ============================================================================
# Section 5: Full Seq2Seq Model (from scratch)
# ============================================================================

class Seq2SeqAttentionScratch(nn.Module):
    """
    Complete encoder-decoder with Bahdanau attention, built from scratch.

    All RNN cells are custom GRUCellScratch, attention is AdditiveAttention.

    Args:
        src_vocab_size: Source vocabulary.
        tgt_vocab_size: Target vocabulary.
        embedding_dim: Embedding size.
        hidden_size: Hidden dimension.
        sos_token: Start-of-sequence token ID.

    Input: src (B, src_len), tgt (B, tgt_len)
    Output: (B, tgt_len, tgt_vocab_size) logits
    """

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 embedding_dim: int = 128, hidden_size: int = 256,
                 sos_token: int = 1):
        super().__init__()
        self.sos_token = sos_token
        annotation_size = hidden_size * 2

        self.encoder = BidirectionalEncoderScratch(src_vocab_size, embedding_dim, hidden_size)
        self.decoder = AttentionDecoderScratch(tgt_vocab_size, embedding_dim,
                                               hidden_size, annotation_size)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.output_proj.out_features

        annotations, hidden = self.encoder(src)

        decoder_input = torch.full((batch_size,), self.sos_token,
                                   dtype=torch.long, device=src.device)
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size, device=src.device)

        for t in range(tgt_len):
            prediction, hidden, _ = self.decoder(decoder_input, hidden, annotations)
            outputs[:, t] = prediction

            if self.training and torch.rand(1).item() < teacher_forcing_ratio:
                decoder_input = tgt[:, t]
            else:
                decoder_input = prediction.argmax(dim=-1)

        return outputs


# ============================================================================
# Section 6: Verification
# ============================================================================

def verify_equivalence():
    """Verify that the from-scratch model produces valid outputs."""
    print("=" * 60)
    print("Verification: Seq2SeqAttentionScratch (Bahdanau)")
    print("=" * 60)

    vocab_size = 12
    batch_size = 4
    src_len = 8
    tgt_len = 8

    model = Seq2SeqAttentionScratch(vocab_size, vocab_size, embedding_dim=32, hidden_size=64)
    model.eval()

    src = torch.randint(2, vocab_size, (batch_size, src_len))
    tgt = torch.randint(2, vocab_size, (batch_size, tgt_len))

    # Test 1: Output shape
    output = model(src, tgt, teacher_forcing_ratio=0.0)
    assert output.shape == (batch_size, tgt_len, vocab_size)
    print(f"[PASS] Output shape: {output.shape}")

    # Test 2: Overfit tiny batch
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    initial_loss = None
    for _ in range(200):
        out = model(src, tgt, teacher_forcing_ratio=1.0)
        loss = F.cross_entropy(out.reshape(-1, vocab_size), tgt.reshape(-1))
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.2
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {loss.item():.4f}")

    print("=" * 60)
    print("All Bahdanau attention tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
