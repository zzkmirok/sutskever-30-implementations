"""
Paper 25: Kolmogorov Complexity and Connections to Learning
Version A: High-Level PyTorch Implementation

Approximates Kolmogorov complexity via neural compression. The key insight:
a sequence's complexity is the length of its shortest description. A neural
autoencoder that compresses well has found a short description, so the
compression ratio approximates relative complexity.

Key concepts:
- Kolmogorov complexity K(x) = length of shortest program producing x
- K(x) is uncomputable, but compression gives an upper bound
- Normalized Compression Distance: NCD(x,y) = (C(xy) - min(C(x),C(y))) / max(C(x),C(y))
- Simple patterns compress well (low K), random strings do not (high K)
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import set_seed


# ============================================================================
# Section 1: Neural Compressor (Autoencoder as Complexity Estimator)
# ============================================================================

class NeuralCompressor(nn.Module):
    """
    Autoencoder that learns to compress sequences. The bottleneck size
    relative to input size gives a compression ratio that approximates
    Kolmogorov complexity.

    Lower reconstruction loss on a sequence => the sequence is more compressible
    => lower Kolmogorov complexity.

    Args:
        input_dim: Length of input sequences.
        bottleneck_dim: Size of compressed representation.
        hidden_dim: Hidden layer width.
        vocab_size: Number of distinct symbols (for embedding).
    """

    def __init__(self, input_dim: int = 64, bottleneck_dim: int = 8,
                 hidden_dim: int = 128, vocab_size: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, hidden_dim)

        # Encoder: maps sequence to compressed bottleneck
        self.encoder = nn.Sequential(
            nn.Linear(input_dim * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, bottleneck_dim),
        )

        # Decoder: reconstructs sequence from bottleneck
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim * vocab_size),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a sequence to its compressed representation.

        Args:
            x: (B, seq_len) integer tensor of symbol indices.
        Returns:
            (B, bottleneck_dim) compressed representation.
        """
        embedded = self.embedding(x)  # (B, seq_len, hidden_dim)
        flat = embedded.view(x.size(0), -1)  # (B, seq_len * hidden_dim)
        return self.encoder(flat)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode compressed representation back to sequence logits.

        Args:
            z: (B, bottleneck_dim) compressed representation.
        Returns:
            (B, seq_len, vocab_size) reconstruction logits.
        """
        out = self.decoder(z)  # (B, seq_len * vocab_size)
        return out.view(-1, self.input_dim, self.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full compression-decompression pass.

        Args:
            x: (B, seq_len) integer tensor.
        Returns:
            (B, seq_len, vocab_size) reconstruction logits.
        """
        z = self.encode(x)
        return self.decode(z)

    def compression_loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute reconstruction loss as proxy for incompressibility.
        Lower loss = more compressible = lower Kolmogorov complexity.

        Args:
            x: (B, seq_len) integer tensor.
        Returns:
            Scalar cross-entropy loss.
        """
        logits = self.forward(x)  # (B, seq_len, vocab_size)
        return F.cross_entropy(logits.view(-1, self.vocab_size), x.view(-1))


# ============================================================================
# Section 2: Normalized Compression Distance (NCD)
# ============================================================================

class NCD:
    """
    Normalized Compression Distance using the neural compressor.

    NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))

    Where C(x) is approximated by the neural compressor's loss (bits needed).
    NCD is a metric: similar sequences have low NCD, dissimilar have high NCD.
    """

    def __init__(self, compressor: NeuralCompressor):
        self.compressor = compressor

    @torch.no_grad()
    def complexity(self, x: torch.Tensor) -> float:
        """
        Estimate complexity of a sequence via compression loss.

        Args:
            x: (1, seq_len) integer tensor.
        Returns:
            Estimated complexity (bits per symbol).
        """
        self.compressor.eval()
        loss = self.compressor.compression_loss(x)
        return loss.item()

    @torch.no_grad()
    def distance(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        Compute NCD between two sequences.

        Uses zlib as a reliable compressor for the distance computation.

        Args:
            x: (1, seq_len) integer tensor.
            y: (1, seq_len) integer tensor.
        Returns:
            NCD value in [0, 1+epsilon].
        """
        x_bytes = bytes(x.squeeze().tolist())
        y_bytes = bytes(y.squeeze().tolist())
        xy_bytes = x_bytes + y_bytes

        cx = len(zlib.compress(x_bytes))
        cy = len(zlib.compress(y_bytes))
        cxy = len(zlib.compress(xy_bytes))

        ncd = (cxy - min(cx, cy)) / max(cx, cy)
        return ncd


# ============================================================================
# Section 3: Complexity Classifier
# ============================================================================

class ComplexityClassifier(nn.Module):
    """
    Classifies sequences as "simple" (compressible) or "random" (incompressible).

    Uses features derived from the sequence statistics to predict complexity class.

    Args:
        input_dim: Sequence length.
        hidden_dim: Hidden layer size.
    """

    def __init__(self, input_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        # Features: raw histogram + entropy-like statistics
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),  # binary: simple vs random
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len) float tensor (normalized sequence values).
        Returns:
            (B, 2) logits for [simple, random].
        """
        return self.net(x)


# ============================================================================
# Section 4: Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed

    set_seed(42)

    seq_len = 32
    vocab_size = 16
    num_samples = 200
    epochs = 100

    print("=" * 60)
    print("Paper 25: Kolmogorov Complexity via Neural Compression")
    print("=" * 60)

    # Generate simple patterns (low complexity)
    simple_seqs = []
    for _ in range(num_samples):
        pattern_len = torch.randint(1, 4, (1,)).item()
        pattern = torch.randint(0, vocab_size, (pattern_len,))
        repeats = seq_len // pattern_len + 1
        seq = pattern.repeat(repeats)[:seq_len]
        simple_seqs.append(seq)
    simple_data = torch.stack(simple_seqs)

    # Generate random sequences (high complexity)
    random_data = torch.randint(0, vocab_size, (num_samples, seq_len))

    # Train neural compressor on simple data
    compressor = NeuralCompressor(
        input_dim=seq_len, bottleneck_dim=8,
        hidden_dim=64, vocab_size=vocab_size
    )
    optimizer = torch.optim.Adam(compressor.parameters(), lr=1e-3)

    print("\nTraining neural compressor on simple patterns...")
    compressor.train()
    for epoch in range(epochs):
        loss = compressor.compression_loss(simple_data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 25 == 0:
            print(f"  Epoch {epoch+1:3d}: loss = {loss.item():.4f}")

    # Evaluate complexity
    compressor.eval()
    with torch.no_grad():
        simple_loss = compressor.compression_loss(simple_data).item()
        random_loss = compressor.compression_loss(random_data).item()

    print(f"\nCompression loss (proxy for complexity):")
    print(f"  Simple patterns: {simple_loss:.4f}")
    print(f"  Random sequences: {random_loss:.4f}")
    print(f"  Ratio (random/simple): {random_loss / simple_loss:.2f}x")

    # NCD demonstration
    ncd = NCD(compressor)
    seq_a = simple_data[0:1]  # repeating pattern
    seq_b = simple_data[1:2]  # another repeating pattern
    seq_c = random_data[0:1]  # random

    dist_similar = ncd.distance(seq_a, seq_b)
    dist_different = ncd.distance(seq_a, seq_c)

    print(f"\nNormalized Compression Distance:")
    print(f"  NCD(simple, simple) = {dist_similar:.4f}")
    print(f"  NCD(simple, random) = {dist_different:.4f}")

    # Verify key property
    assert random_loss > simple_loss, "Random should have higher complexity!"
    print("\n[PASS] Random sequences have higher complexity than simple patterns")
    print("=" * 60)
