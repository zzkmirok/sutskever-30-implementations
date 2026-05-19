"""
Paper 02: The Unreasonable Effectiveness of Recurrent Neural Networks (Karpathy)
Version A: High-Level PyTorch Implementation

Character-level language model using nn.RNN/nn.GRU/nn.LSTM.
Demonstrates text generation by predicting the next character given previous ones.

Architecture:
    Character Embedding -> RNN/GRU/LSTM -> Linear -> softmax -> next character
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Character-Level RNN Language Model
# ============================================================================

class CharRNN(nn.Module):
    """
    Character-level recurrent language model.

    Supports multiple RNN variants via a single interface. Learns to predict
    the next character given a sequence of previous characters, enabling
    text generation by sampling autoregressively.

    Args:
        vocab_size: Number of unique characters.
        embedding_dim: Character embedding dimension.
        hidden_size: RNN hidden state size.
        num_layers: Number of stacked RNN layers.
        rnn_type: One of 'rnn', 'gru', 'lstm'.
        dropout: Dropout between RNN layers.

    Input: (B, seq_len) character indices
    Output: (B, seq_len, vocab_size) logits for next character at each position
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 64,
                 hidden_size: int = 256, num_layers: int = 2,
                 rnn_type: str = "lstm", dropout: float = 0.2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        rnn_cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[self.rnn_type]
        self.rnn = rnn_cls(
            embedding_dim, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, hidden=None):
        """
        Forward pass.

        Args:
            x: (B, seq_len) character indices.
            hidden: Optional initial hidden state.

        Returns:
            logits: (B, seq_len, vocab_size) predictions at each position.
            hidden: Final hidden state for continued generation.
        """
        embedded = self.dropout(self.embedding(x))
        output, hidden = self.rnn(embedded, hidden)
        logits = self.output_proj(self.dropout(output))
        return logits, hidden

    @torch.no_grad()
    def generate(self, start_char: int, length: int = 200,
                 temperature: float = 0.8, device: str = "cpu") -> list[int]:
        """
        Generate text character by character via autoregressive sampling.

        Args:
            start_char: Starting character index.
            length: Number of characters to generate.
            temperature: Sampling temperature (lower = more deterministic).
            device: Device for computation.

        Returns:
            List of generated character indices.
        """
        self.eval()
        generated = [start_char]
        x = torch.tensor([[start_char]], device=device)
        hidden = None

        for _ in range(length - 1):
            logits, hidden = self(x, hidden)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_char = torch.multinomial(probs, 1)
            generated.append(next_char.item())
            x = next_char

        return generated


# ============================================================================
# Section 2: Character Vocabulary
# ============================================================================

class CharVocab:
    """
    Character-level vocabulary mapping characters to indices and back.

    Args:
        text: Full training text to build vocabulary from.
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        self.size = len(chars)

    def encode(self, text: str) -> list[int]:
        """Convert text string to list of character indices."""
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, indices: list[int]) -> str:
        """Convert list of character indices back to text."""
        return "".join(self.idx_to_char[i] for i in indices)


# ============================================================================
# Section 3: Dataset
# ============================================================================

class CharDataset(torch.utils.data.Dataset):
    """
    Character sequence dataset for language modeling.

    Splits text into overlapping chunks of seq_len characters.
    Input is chars[i:i+seq_len], target is chars[i+1:i+seq_len+1].

    Args:
        text_indices: List of encoded character indices.
        seq_len: Sequence length for each training sample.
    """

    def __init__(self, text_indices: list[int], seq_len: int = 50):
        self.data = torch.tensor(text_indices, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return x, y


# ============================================================================
# Section 4: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, GenericTask, PerplexityMetric
    from torch.utils.data import DataLoader
    import types

    set_seed(42)

    # Synthetic training text (repeating patterns for quick convergence)
    text = "hello world! " * 200 + "the quick brown fox jumps over the lazy dog. " * 200
    vocab = CharVocab(text)
    encoded = vocab.encode(text)

    train_ds = CharDataset(encoded[:int(len(encoded) * 0.9)], seq_len=50)
    val_ds = CharDataset(encoded[int(len(encoded) * 0.9):], seq_len=50)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    model = CharRNN(vocab.size, embedding_dim=32, hidden_size=128, num_layers=2, rnn_type="lstm")
    print(f"Vocab size: {vocab.size}, Parameters: {sum(p.numel() for p in model.parameters()):,}")

    task = GenericTask(model=model, loss_fn=nn.CrossEntropyLoss(),
                       metrics=[PerplexityMetric()], optimizer_params={"lr": 2e-3})

    # Custom LM step (reshape for cross-entropy)
    def lm_step(self, batch):
        self.model.train()
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        self.optimizer.zero_grad()
        logits, _ = self.model(x)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), y.reshape(B * S))
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.optimizer.step()
        for m in self.train_metrics:
            m.update(logits.detach(), y)
        return {"loss": loss.item()}

    @torch.no_grad()
    def lm_val_step(self, batch):
        self.model.eval()
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        logits, _ = self.model(x)
        B, S, V = logits.shape
        loss = self.loss_fn(logits.reshape(B * S, V), y.reshape(B * S))
        for m in self.val_metrics:
            m.update(logits, y)
        return {"loss": loss.item()}

    task.training_step = types.MethodType(lm_step, task)
    task.validation_step = types.MethodType(lm_val_step, task)

    trainer = MyTrainer(max_epochs=10)
    trainer.fit(task, train_loader, val_loader)

    # Generate sample text
    generated_indices = model.generate(vocab.char_to_idx["h"], length=100, temperature=0.5)
    print(f"\nGenerated: {vocab.decode(generated_indices)}")
