"""
Paper 14: Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau Attention)
Version A: High-Level PyTorch Implementation

Uses nn.GRU/nn.LSTM with a clean attention mechanism for sequence-to-sequence
translation. Demonstrates the standard encoder-decoder with attention pattern.

Architecture:
    Bidirectional Encoder (nn.GRU) -> Additive Attention -> Decoder (nn.GRU)

Task: Sequence reversal (synthetic) — easily swappable for real translation.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Encoder — Bidirectional GRU
# ============================================================================

class Encoder(nn.Module):
    """
    Bidirectional GRU encoder that produces annotations for each input position.

    Processes the input sequence in both forward and backward directions,
    concatenating hidden states to form rich context representations.

    Args:
        vocab_size: Source vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: GRU hidden size (output annotations are 2*hidden_size).
        num_layers: Number of GRU layers.
        dropout: Dropout rate.

    Input: (B, src_len) source token indices
    Output: annotations (B, src_len, 2*hidden_size), final_hidden (num_layers, B, hidden_size)
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_size: int = 256, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.GRU(
            embedding_dim, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            src: (B, src_len) source tokens.
        Returns:
            annotations: (B, src_len, 2*hidden_size) per-position encoder outputs.
            hidden: (num_layers, B, hidden_size) for decoder initialization.
        """
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)
        # hidden shape: (num_layers*2, B, hidden_size) -> take forward+backward of last layer
        # Combine forward and backward final states for decoder init
        # hidden[-2] = forward final, hidden[-1] = backward final
        hidden = hidden.view(self.rnn.num_layers, 2, -1, self.rnn.hidden_size)
        hidden = hidden[-1]  # Last layer: (2, B, hidden_size)
        hidden = hidden.sum(dim=0, keepdim=True)  # (1, B, hidden_size) — simple sum
        return outputs, hidden


# ============================================================================
# Section 2: Bahdanau (Additive) Attention
# ============================================================================

class BahdanauAttention(nn.Module):
    """
    Additive attention mechanism (Bahdanau et al., 2014).

    Computes alignment scores using a learned feed-forward network:
        score(s_i, h_j) = v^T * tanh(W_s * s_i + W_h * h_j)

    This allows the decoder to focus on different parts of the source
    sequence at each generation step.

    Args:
        hidden_size: Decoder hidden state dimension.
        annotation_size: Encoder annotation dimension (2*enc_hidden for bidirectional).

    Input:
        decoder_hidden: (B, hidden_size) current decoder state
        annotations: (B, src_len, annotation_size) encoder outputs
    Output:
        context: (B, annotation_size) weighted sum of annotations
        weights: (B, src_len) attention weights
    """

    def __init__(self, hidden_size: int, annotation_size: int):
        super().__init__()
        self.W_s = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_h = nn.Linear(annotation_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_hidden: torch.Tensor,
                annotations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute context vector via additive attention.

        Args:
            decoder_hidden: (B, hidden_size) previous decoder hidden state.
            annotations: (B, src_len, annotation_size) encoder outputs.
        """
        # decoder_hidden: (B, hidden_size) -> (B, 1, hidden_size) for broadcasting
        query = self.W_s(decoder_hidden).unsqueeze(1)  # (B, 1, hidden_size)
        keys = self.W_h(annotations)  # (B, src_len, hidden_size)

        # Additive score: v * tanh(W_s*s + W_h*h)
        energy = torch.tanh(query + keys)  # (B, src_len, hidden_size)
        scores = self.v(energy).squeeze(-1)  # (B, src_len)

        # Normalize to get attention weights
        weights = F.softmax(scores, dim=-1)  # (B, src_len)

        # Weighted sum of annotations
        context = torch.bmm(weights.unsqueeze(1), annotations).squeeze(1)  # (B, ann_size)
        return context, weights


# ============================================================================
# Section 3: Decoder with Attention
# ============================================================================

class AttentionDecoder(nn.Module):
    """
    GRU decoder with Bahdanau attention.

    At each step:
        1. Compute attention over encoder annotations
        2. Concatenate context with embedded input
        3. Update decoder state with GRU
        4. Produce output token prediction

    Args:
        vocab_size: Target vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_size: Decoder GRU hidden size.
        annotation_size: Encoder annotation dimension.
        dropout: Dropout rate.

    Input: tgt_token (B,), prev_hidden (1, B, hidden), annotations (B, src_len, ann)
    Output: prediction (B, vocab_size), new_hidden (1, B, hidden), attn_weights (B, src_len)
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_size: int = 256, annotation_size: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.attention = BahdanauAttention(hidden_size, annotation_size)
        self.rnn = nn.GRU(embedding_dim + annotation_size, hidden_size, batch_first=True)
        self.output_proj = nn.Linear(hidden_size + annotation_size + embedding_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token: torch.Tensor, hidden: torch.Tensor,
                annotations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One decoding step.

        Args:
            tgt_token: (B,) current input token index.
            hidden: (1, B, hidden_size) previous decoder hidden state.
            annotations: (B, src_len, annotation_size) encoder outputs.
        """
        embedded = self.dropout(self.embedding(tgt_token))  # (B, emb_dim)

        # Attention: use previous hidden state to attend to encoder outputs
        context, attn_weights = self.attention(hidden.squeeze(0), annotations)

        # GRU input: concatenate embedding and context
        rnn_input = torch.cat([embedded, context], dim=1).unsqueeze(1)  # (B, 1, emb+ann)
        output, hidden = self.rnn(rnn_input, hidden)

        # Prediction: combine GRU output, context, and embedding
        output = output.squeeze(1)  # (B, hidden_size)
        prediction = self.output_proj(torch.cat([output, context, embedded], dim=1))

        return prediction, hidden, attn_weights


# ============================================================================
# Section 4: Full Seq2Seq Model with Attention
# ============================================================================

class Seq2SeqAttention(nn.Module):
    """
    Complete encoder-decoder model with Bahdanau attention.

    Supports teacher forcing during training (feed ground-truth tokens)
    and autoregressive generation during inference.

    Args:
        src_vocab_size: Source vocabulary size.
        tgt_vocab_size: Target vocabulary size.
        embedding_dim: Shared embedding dimension.
        hidden_size: Hidden state size for encoder/decoder.
        num_encoder_layers: Encoder GRU layers.
        dropout: Dropout rate.
        sos_token: Start-of-sequence token index.

    Input: src (B, src_len), tgt (B, tgt_len) — tgt used for teacher forcing
    Output: (B, tgt_len, tgt_vocab_size) logits
    """

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 embedding_dim: int = 128, hidden_size: int = 256,
                 num_encoder_layers: int = 1, dropout: float = 0.1,
                 sos_token: int = 1):
        super().__init__()
        self.sos_token = sos_token
        annotation_size = hidden_size * 2  # bidirectional

        self.encoder = Encoder(src_vocab_size, embedding_dim, hidden_size,
                               num_encoder_layers, dropout)
        self.decoder = AttentionDecoder(tgt_vocab_size, embedding_dim,
                                        hidden_size, annotation_size, dropout)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        """
        Args:
            src: (B, src_len) source sequences.
            tgt: (B, tgt_len) target sequences (for teacher forcing).
            teacher_forcing_ratio: Probability of using ground-truth token as next input.

        Returns:
            (B, tgt_len, tgt_vocab_size) output logits.
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.output_proj.out_features

        # Encode source
        annotations, hidden = self.encoder(src)

        # Initialize decoder input with SOS token
        decoder_input = torch.full((batch_size,), self.sos_token,
                                   dtype=torch.long, device=src.device)

        # Collect outputs at each step
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size, device=src.device)

        for t in range(tgt_len):
            prediction, hidden, _ = self.decoder(decoder_input, hidden, annotations)
            outputs[:, t] = prediction

            # Teacher forcing: use ground truth or model prediction
            if self.training and torch.rand(1).item() < teacher_forcing_ratio:
                decoder_input = tgt[:, t]
            else:
                decoder_input = prediction.argmax(dim=-1)

        return outputs


# ============================================================================
# Section 5: Task Factory
# ============================================================================

def create_seq2seq_task(src_vocab_size: int, tgt_vocab_size: int,
                        device: str | None = None, **model_kwargs):
    """Factory function to create a Seq2Seq task for training."""
    from core import GenericTask, AccuracyMetric
    import types

    model = Seq2SeqAttention(src_vocab_size, tgt_vocab_size, **model_kwargs)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD

    task = GenericTask(
        model=model,
        loss_fn=loss_fn,
        metrics=[AccuracyMetric()],
        device=device,
        optimizer_params={"lr": 1e-3},
    )

    # Custom step for seq2seq: batch is (src, tgt), reshape logits
    def seq2seq_training_step(self, batch):
        self.model.train()
        src, tgt = batch
        src, tgt = src.to(self.device), tgt.to(self.device)
        self.optimizer.zero_grad()
        # Model expects tgt for teacher forcing; output is shifted predictions
        output = self.model(src, tgt)
        # output: (B, tgt_len, V), target: (B, tgt_len)
        B, T, V = output.shape
        loss = self.loss_fn(output.reshape(B * T, V), tgt.reshape(B * T))
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        for m in self.train_metrics:
            m.update(output.reshape(B * T, V).detach(), tgt.reshape(B * T))
        return {"loss": loss.item()}

    @torch.no_grad()
    def seq2seq_validation_step(self, batch):
        self.model.eval()
        src, tgt = batch
        src, tgt = src.to(self.device), tgt.to(self.device)
        output = self.model(src, tgt, teacher_forcing_ratio=0.0)
        B, T, V = output.shape
        loss = self.loss_fn(output.reshape(B * T, V), tgt.reshape(B * T))
        for m in self.val_metrics:
            m.update(output.reshape(B * T, V), tgt.reshape(B * T))
        return {"loss": loss.item()}

    task.training_step = types.MethodType(seq2seq_training_step, task)
    task.validation_step = types.MethodType(seq2seq_validation_step, task)
    return task


# ============================================================================
# Section 6: Standalone Demo — Sequence Reversal Task
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, EarlyStopping
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)

    # Synthetic task: reverse a sequence of tokens
    VOCAB_SIZE = 12  # tokens 3-11 + PAD(0), SOS(1), EOS(2)
    SEQ_LEN = 8
    NUM_SAMPLES = 2000

    # Generate source sequences and their reversals as targets
    src_data = torch.randint(3, VOCAB_SIZE, (NUM_SAMPLES, SEQ_LEN))
    tgt_data = src_data.flip(dims=[1])  # Reverse

    train_ds = TensorDataset(src_data[:1600], tgt_data[:1600])
    val_ds = TensorDataset(src_data[1600:], tgt_data[1600:])
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    task = create_seq2seq_task(VOCAB_SIZE, VOCAB_SIZE, hidden_size=128)
    print(f"Parameters: {sum(p.numel() for p in task.model.parameters()):,}")

    trainer = MyTrainer(max_epochs=30, callbacks=[EarlyStopping(patience=7)])
    trainer.fit(task, train_loader, val_loader)
