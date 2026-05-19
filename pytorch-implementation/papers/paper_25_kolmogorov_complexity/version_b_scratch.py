"""
Paper 25: Kolmogorov Complexity and Connections to Learning
Version B: From-Scratch Implementation

Implements complexity estimation from first principles using:
- LZW-style compression with tensor operations
- Shannon entropy estimation
- Normalized Compression Distance (NCD) from raw compression lengths
- A learnable complexity predictor trained on compression baselines

Key insight: Kolmogorov complexity is uncomputable, but practical compressors
(LZW, gzip) give upper bounds. We can train neural networks to approximate
these bounds and generalize to unseen sequences.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import set_seed, get_device


# ============================================================================
# Section 1: LZW Compressor Using Tensor Operations
# ============================================================================

class LZWCompressorTensor:
    """
    Lempel-Ziv-Welch style compression using dictionary-based encoding.

    Operates on integer sequences. Builds a dictionary of seen subsequences
    and encodes new symbols by referencing existing dictionary entries.
    Uses tensor operations where possible for batch processing.

    The compressed length (number of dictionary codes emitted) is an upper
    bound on Kolmogorov complexity.
    """

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size

    def compress_length(self, sequence: torch.Tensor) -> int:
        """
        Compute compressed length of a sequence using LZW-like encoding.

        Builds dictionary on the fly. Each new pattern not in dictionary
        costs one code emission. More repetitive sequences produce fewer codes.

        Args:
            sequence: 1D integer tensor of symbol indices.
        Returns:
            Number of codes emitted (compressed length).
        """
        seq = sequence.tolist()
        if len(seq) == 0:
            return 0

        # Initialize dictionary with single symbols
        dictionary = {(s,): i for i, s in enumerate(range(self.vocab_size))}
        next_code = self.vocab_size

        codes_emitted = 0
        current = (seq[0],)

        for symbol in seq[1:]:
            current_plus = current + (symbol,)
            if current_plus in dictionary:
                current = current_plus
            else:
                codes_emitted += 1
                dictionary[current_plus] = next_code
                next_code += 1
                current = (symbol,)

        codes_emitted += 1  # Emit final code
        return codes_emitted

    def compress_batch(self, sequences: torch.Tensor) -> torch.Tensor:
        """
        Compute compressed lengths for a batch of sequences.

        Args:
            sequences: (B, seq_len) integer tensor.
        Returns:
            (B,) tensor of compressed lengths.
        """
        lengths = []
        for i in range(sequences.size(0)):
            length = self.compress_length(sequences[i])
            lengths.append(length)
        return torch.tensor(lengths, dtype=torch.float32)


# ============================================================================
# Section 2: Entropy Estimator (From Scratch)
# ============================================================================

class EntropyEstimator:
    """
    Estimate Shannon entropy of sequences from scratch.

    H(X) = -sum(p(x) * log2(p(x))) for all symbols x in the alphabet.

    Shannon entropy gives a lower bound on the average bits per symbol
    for any compressor, related to Kolmogorov complexity via:
        H(X) <= K(X)/n + O(log(n)/n) for ergodic sources.
    """

    @staticmethod
    def estimate(sequence: torch.Tensor, vocab_size: int = 256) -> float:
        """
        Compute Shannon entropy of a sequence.

        Args:
            sequence: 1D integer tensor of symbol indices.
            vocab_size: Size of the alphabet.
        Returns:
            Entropy in bits per symbol.
        """
        counts = torch.zeros(vocab_size)
        for s in sequence.tolist():
            counts[s] += 1

        # Normalize to probabilities
        probs = counts / counts.sum()

        # Remove zeros to avoid log(0)
        probs = probs[probs > 0]

        # H = -sum(p * log2(p))
        entropy = -(probs * torch.log2(probs)).sum().item()
        return entropy

    @staticmethod
    def estimate_batch(sequences: torch.Tensor, vocab_size: int = 256) -> torch.Tensor:
        """
        Compute entropy for a batch of sequences using tensor operations.

        Args:
            sequences: (B, seq_len) integer tensor.
            vocab_size: Alphabet size.
        Returns:
            (B,) tensor of entropy values.
        """
        batch_size = sequences.size(0)
        entropies = torch.zeros(batch_size)

        for i in range(batch_size):
            # Count occurrences using one-hot trick
            one_hot = F.one_hot(sequences[i].long(), num_classes=vocab_size).float()
            counts = one_hot.sum(dim=0)
            probs = counts / counts.sum()
            # Mask zeros
            mask = probs > 0
            log_probs = torch.zeros_like(probs)
            log_probs[mask] = torch.log2(probs[mask])
            entropies[i] = -(probs * log_probs).sum()

        return entropies


# ============================================================================
# Section 3: Normalized Compression Distance (From Scratch)
# ============================================================================

class NCDScratch:
    """
    Normalized Compression Distance using raw compression lengths.

    NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))

    Properties:
    - NCD in [0, 1+epsilon] (epsilon due to compressor suboptimality)
    - NCD ~ 0: x and y are very similar (one compresses given the other)
    - NCD ~ 1: x and y share no information

    Uses zlib (Python stdlib) as the underlying compressor.
    """

    @staticmethod
    def compress_length(data: bytes) -> int:
        """Get compressed length using zlib."""
        return len(zlib.compress(data))

    @staticmethod
    def sequence_to_bytes(seq: torch.Tensor) -> bytes:
        """Convert integer tensor to bytes for compression."""
        return bytes(seq.view(-1).tolist())

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        Compute NCD between two sequences.

        Args:
            x: 1D integer tensor.
            y: 1D integer tensor.
        Returns:
            NCD value.
        """
        x_bytes = self.sequence_to_bytes(x)
        y_bytes = self.sequence_to_bytes(y)
        xy_bytes = x_bytes + y_bytes

        cx = self.compress_length(x_bytes)
        cy = self.compress_length(y_bytes)
        cxy = self.compress_length(xy_bytes)

        ncd = (cxy - min(cx, cy)) / max(cx, cy)
        return ncd

    def distance_matrix(self, sequences: list[torch.Tensor]) -> torch.Tensor:
        """
        Compute pairwise NCD matrix for a list of sequences.

        Args:
            sequences: List of 1D integer tensors.
        Returns:
            (N, N) distance matrix.
        """
        n = len(sequences)
        matrix = torch.zeros(n, n)
        for i in range(n):
            for j in range(i + 1, n):
                d = self.distance(sequences[i], sequences[j])
                matrix[i, j] = d
                matrix[j, i] = d
        return matrix


# ============================================================================
# Section 4: Learnable Complexity Predictor
# ============================================================================

class LearnableComplexity(nn.Module):
    """
    A small neural network trained to predict Kolmogorov complexity
    (approximated by gzip compressed length) from raw sequences.

    Architecture: sequence -> feature extraction -> complexity score.

    The network learns patterns that correlate with compressibility:
    repetition, low entropy, simple structure.

    Args:
        seq_len: Input sequence length.
        vocab_size: Number of distinct symbols.
        hidden_dim: Hidden layer width.
    """

    def __init__(self, seq_len: int = 64, vocab_size: int = 256, hidden_dim: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Embed symbols and process with 1D convolutions for local patterns
        self.embed = nn.Embedding(vocab_size, 16)
        self.conv1 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=3, padding=1)

        # Predict scalar complexity score
        self.head = nn.Sequential(
            nn.Linear(32, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict complexity score for input sequences.

        Args:
            x: (B, seq_len) integer tensor.
        Returns:
            (B, 1) predicted complexity scores.
        """
        emb = self.embed(x)  # (B, seq_len, 16)
        emb = emb.transpose(1, 2)  # (B, 16, seq_len)
        h = F.relu(self.conv1(emb))  # (B, 32, seq_len)
        h = F.relu(self.conv2(h))  # (B, 32, seq_len)
        # Global average pooling over sequence
        h = h.mean(dim=2)  # (B, 32)
        return self.head(h)  # (B, 1)


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify that complexity measures behave correctly:
    1. Simple sequences have lower complexity than random
    2. NCD between similar < NCD between dissimilar
    3. Neural compressor achieves better compression on structured data
    4. Complexity ordering: constant < periodic < random
    """
    set_seed(42)
    device = get_device()

    print("=" * 60)
    print("Verification: Kolmogorov Complexity Estimation")
    print("=" * 60)

    seq_len = 64
    vocab_size = 16

    # Create test sequences with known complexity ordering
    # Constant: "aaaa..." (lowest complexity)
    constant_seq = torch.zeros(seq_len, dtype=torch.long)
    # Periodic: "abababab..." (medium-low complexity)
    periodic_seq = torch.tensor([0, 1] * (seq_len // 2), dtype=torch.long)
    # Complex periodic: "abcabcabc..."
    complex_periodic = torch.tensor([0, 1, 2, 3] * (seq_len // 4), dtype=torch.long)
    # Random (highest complexity)
    random_seq = torch.randint(0, vocab_size, (seq_len,))

    # --- Test 1: LZW compression length ordering ---
    print("\n[Test 1] LZW compressed lengths:")
    lzw = LZWCompressorTensor(vocab_size=vocab_size)
    c_const = lzw.compress_length(constant_seq)
    c_periodic = lzw.compress_length(periodic_seq)
    c_complex = lzw.compress_length(complex_periodic)
    c_random = lzw.compress_length(random_seq)

    print(f"  Constant ('aaaa...'): {c_const}")
    print(f"  Periodic ('abab...'): {c_periodic}")
    print(f"  Complex periodic:     {c_complex}")
    print(f"  Random:               {c_random}")

    assert c_const <= c_periodic <= c_random, \
        f"Expected constant <= periodic <= random, got {c_const}, {c_periodic}, {c_random}"
    print("  [PASS] Complexity ordering: constant <= periodic <= random")

    # --- Test 2: Entropy ordering ---
    print("\n[Test 2] Shannon entropy:")
    entropy_est = EntropyEstimator()
    e_const = entropy_est.estimate(constant_seq, vocab_size)
    e_periodic = entropy_est.estimate(periodic_seq, vocab_size)
    e_random = entropy_est.estimate(random_seq, vocab_size)

    print(f"  Constant:  {e_const:.4f} bits/symbol")
    print(f"  Periodic:  {e_periodic:.4f} bits/symbol")
    print(f"  Random:    {e_random:.4f} bits/symbol")

    assert e_const < e_periodic < e_random, \
        f"Expected entropy: constant < periodic < random"
    print("  [PASS] Entropy ordering: constant < periodic < random")

    # --- Test 3: NCD between similar vs dissimilar ---
    print("\n[Test 3] Normalized Compression Distance:")
    ncd = NCDScratch()

    # Two periodic sequences are more similar to each other than to random
    periodic2 = torch.tensor([2, 3] * (seq_len // 2), dtype=torch.long)
    ncd_similar = ncd.distance(periodic_seq, periodic2)
    ncd_dissimilar = ncd.distance(periodic_seq, random_seq)

    print(f"  NCD(periodic1, periodic2) = {ncd_similar:.4f}")
    print(f"  NCD(periodic, random)     = {ncd_dissimilar:.4f}")

    assert ncd_similar < ncd_dissimilar, \
        f"Expected NCD(similar) < NCD(dissimilar), got {ncd_similar:.4f} >= {ncd_dissimilar:.4f}"
    print("  [PASS] Similar sequences have lower NCD than dissimilar")

    # --- Test 4: Neural compressor on structured vs random data ---
    print("\n[Test 4] Neural compressor (LearnableComplexity):")

    # Generate training data: sequences with their gzip complexity
    num_train = 100
    train_seqs = []
    train_targets = []

    for _ in range(num_train // 2):
        # Simple: short repeating pattern
        pat_len = torch.randint(1, 4, (1,)).item()
        pat = torch.randint(0, vocab_size, (pat_len,))
        seq = pat.repeat(seq_len // pat_len + 1)[:seq_len]
        train_seqs.append(seq)
        compressed_len = len(zlib.compress(bytes(seq.tolist())))
        train_targets.append(compressed_len)

    for _ in range(num_train // 2):
        # Random
        seq = torch.randint(0, vocab_size, (seq_len,))
        train_seqs.append(seq)
        compressed_len = len(zlib.compress(bytes(seq.tolist())))
        train_targets.append(compressed_len)

    train_x = torch.stack(train_seqs)
    train_y = torch.tensor(train_targets, dtype=torch.float32).unsqueeze(1)

    # Normalize targets
    y_mean = train_y.mean()
    y_std = train_y.std() + 1e-8
    train_y_norm = (train_y - y_mean) / y_std

    # Train learnable complexity predictor
    model = LearnableComplexity(seq_len=seq_len, vocab_size=vocab_size, hidden_dim=32)
    model.to(device)
    train_x = train_x.to(device)
    train_y_norm = train_y_norm.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    initial_loss = None
    for epoch in range(200):
        pred = model(train_x)
        loss = F.mse_loss(pred, train_y_norm)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    print(f"  Training loss: {initial_loss:.4f} -> {final_loss:.4f}")
    assert final_loss < initial_loss * 0.5, \
        f"Expected loss reduction, got {initial_loss:.4f} -> {final_loss:.4f}"

    # Verify the model predicts higher complexity for random sequences
    model.eval()
    with torch.no_grad():
        simple_batch = train_x[:num_train // 2]
        random_batch = train_x[num_train // 2:]
        simple_pred = model(simple_batch).mean().item()
        random_pred = model(random_batch).mean().item()

    print(f"  Avg predicted complexity (simple):  {simple_pred:.4f}")
    print(f"  Avg predicted complexity (random):  {random_pred:.4f}")
    assert random_pred > simple_pred, \
        "Expected higher predicted complexity for random sequences"
    print("  [PASS] Neural predictor assigns higher complexity to random data")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("All Kolmogorov complexity verification tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
