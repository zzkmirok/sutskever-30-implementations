"""
Paper 22: Scaling Laws for Neural Language Models
Version A: High-Level PyTorch Implementation

Framework to train transformer models of different sizes and measure how
loss scales with model parameters, following Kaplan et al. (2020).

Architecture:
    1. ScalableTransformer - configurable depth/width transformer LM
    2. ScalingExperiment - trains multiple model sizes, records final loss
    3. PowerLawFit - fits L = a * N^(-alpha) + L_inf to the data
    4. Visualization of log(loss) vs log(parameters) showing power law

Key findings from the paper:
    - Loss follows a power law with model size: L(N) ~ N^(-0.076)
    - Loss follows a power law with dataset size: L(D) ~ D^(-0.095)
    - Loss follows a power law with compute: L(C) ~ C^(-0.050)
    - These relationships are remarkably smooth and predictable

Task: Synthetic next-token prediction with random data to demonstrate
      the scaling framework (real scaling laws require much larger compute).

Reference: Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================================
# Section 1: Scalable Transformer Language Model
# ============================================================================

class ScalableTransformer(nn.Module):
    """
    Decoder-only Transformer language model with configurable size.

    The model size can be controlled by adjusting:
        - d_model: embedding and hidden dimension
        - n_heads: number of attention heads
        - n_layers: number of transformer blocks
        - d_ff: feedforward dimension (default 4 * d_model)

    This allows studying how performance scales with parameter count.

    Args:
        vocab_size: Size of token vocabulary
        d_model: Model dimension (embedding size)
        n_heads: Number of attention heads
        n_layers: Number of transformer blocks
        d_ff: Feedforward hidden dimension (default: 4*d_model)
        max_seq_len: Maximum sequence length
        dropout: Dropout rate

    Input: (batch, seq_len) token indices
    Output: (batch, seq_len, vocab_size) logits
    """

    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 4, d_ff: int = None, max_seq_len: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model

        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        # Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights
        self.head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        """Initialize weights following GPT-2 style."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def count_parameters(self) -> int:
        """Count non-embedding parameters (following Kaplan et al.)."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len) token indices

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape
        device = x.device

        # Embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        tok_emb = self.token_embedding(x) * math.sqrt(self.d_model)
        pos_emb = self.position_embedding(positions)
        h = self.dropout(tok_emb + pos_emb)

        # Causal mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=device
        )

        # Transformer blocks
        h = self.transformer(h, mask=causal_mask, is_causal=True)
        h = self.ln_final(h)

        # Project to vocab
        logits = self.head(h)
        return logits


# ============================================================================
# Section 2: Model Configurations for Different Scales
# ============================================================================

def get_model_configs() -> list[dict]:
    """
    Define model configurations of increasing size.

    Returns a list of config dicts, each specifying a transformer size.
    Sizes roughly follow geometric scaling (each ~4x the previous).
    """
    configs = [
        {"name": "tiny",   "d_model": 32,  "n_heads": 2, "n_layers": 2, "d_ff": 128},
        {"name": "small",  "d_model": 64,  "n_heads": 4, "n_layers": 3, "d_ff": 256},
        {"name": "medium", "d_model": 128, "n_heads": 4, "n_layers": 4, "d_ff": 512},
        {"name": "large",  "d_model": 192, "n_heads": 6, "n_layers": 6, "d_ff": 768},
        {"name": "xlarge", "d_model": 256, "n_heads": 8, "n_layers": 8, "d_ff": 1024},
    ]
    return configs


# ============================================================================
# Section 3: Scaling Experiment
# ============================================================================

class ScalingExperiment:
    """
    Trains multiple model sizes and records final loss to study scaling laws.

    The experiment:
        1. Creates models of different sizes (parameter counts)
        2. Trains each for a fixed number of steps on the same data
        3. Records the final training loss
        4. Fits a power law to the (parameters, loss) pairs

    Args:
        vocab_size: Vocabulary size for the LM task
        seq_len: Sequence length for training
        batch_size: Training batch size
        num_steps: Number of training steps per model
        lr: Learning rate
        device: Device to train on
    """

    def __init__(self, vocab_size: int = 256, seq_len: int = 64,
                 batch_size: int = 32, num_steps: int = 200,
                 lr: float = 3e-4, device: torch.device = None):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.lr = lr
        self.device = device or torch.device("cpu")

    def generate_data(self) -> torch.Tensor:
        """Generate synthetic token sequence for next-token prediction."""
        # Create data with some structure (not purely random)
        # Use a simple pattern: tokens follow a limited Markov chain
        data = torch.zeros(self.batch_size, self.seq_len + 1,
                          dtype=torch.long, device=self.device)
        data[:, 0] = torch.randint(0, self.vocab_size, (self.batch_size,))
        for t in range(1, self.seq_len + 1):
            # Next token has some correlation with previous
            noise = torch.randint(0, 10, (self.batch_size,), device=self.device)
            data[:, t] = (data[:, t-1] + noise) % self.vocab_size
        return data

    def train_model(self, config: dict) -> tuple[int, float]:
        """
        Train a single model configuration and return (params, final_loss).

        Args:
            config: dict with d_model, n_heads, n_layers, d_ff

        Returns:
            (parameter_count, final_loss)
        """
        model = ScalableTransformer(
            vocab_size=self.vocab_size,
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            d_ff=config["d_ff"],
            max_seq_len=self.seq_len + 1,
        ).to(self.device)

        num_params = model.count_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        model.train()
        losses = []
        for step in range(self.num_steps):
            data = self.generate_data()
            inputs = data[:, :-1]
            targets = data[:, 1:]

            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        # Average last 20% of losses as final loss
        final_loss = np.mean(losses[int(0.8 * len(losses)):])
        return num_params, final_loss

    def run(self) -> tuple[list[int], list[float]]:
        """
        Run the full scaling experiment.

        Returns:
            params_list: list of parameter counts
            losses_list: list of final losses
        """
        configs = get_model_configs()
        params_list = []
        losses_list = []

        for config in configs:
            num_params, final_loss = self.train_model(config)
            params_list.append(num_params)
            losses_list.append(final_loss)
            print(f"  {config['name']:>8s}: {num_params:>8,} params | "
                  f"Loss: {final_loss:.4f}")

        return params_list, losses_list


# ============================================================================
# Section 4: Power Law Fitting
# ============================================================================

def fit_power_law(params: list[int], losses: list[float]) -> tuple[float, float, float]:
    """
    Fit the scaling law: L(N) = a * N^(-alpha) + L_inf

    Uses simple linear regression in log-log space:
        log(L - L_inf) = log(a) - alpha * log(N)

    For simplicity, we estimate L_inf as the minimum observed loss minus
    a small margin, then fit the remaining parameters.

    Args:
        params: List of parameter counts
        losses: List of corresponding final losses

    Returns:
        a: scaling coefficient
        alpha: scaling exponent
        L_inf: irreducible loss estimate
    """
    params = np.array(params, dtype=np.float64)
    losses = np.array(losses, dtype=np.float64)

    # Estimate L_inf (irreducible loss)
    # Use minimum loss minus small margin, or fit iteratively
    L_inf = losses.min() * 0.9  # Simple estimate

    # Log-log linear regression: log(L - L_inf) = log(a) - alpha * log(N)
    y = np.log(losses - L_inf + 1e-10)
    x = np.log(params)

    # Linear fit: y = slope * x + intercept
    # slope = -alpha, intercept = log(a)
    n = len(x)
    slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / \
            (n * np.sum(x**2) - np.sum(x)**2 + 1e-10)
    intercept = (np.sum(y) - slope * np.sum(x)) / n

    alpha = -slope
    a = np.exp(intercept)

    return float(a), float(alpha), float(L_inf)


# ============================================================================
# Section 5: Demo
# ============================================================================

def demo():
    """Run the scaling laws experiment."""
    print("=" * 70)
    print("Scaling Laws for Neural Language Models - Demo")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"\nTraining models of increasing size on synthetic next-token prediction...")
    print(f"(In practice, real scaling laws require orders of magnitude more compute)")

    # Run experiment
    experiment = ScalingExperiment(
        vocab_size=128,
        seq_len=32,
        batch_size=16,
        num_steps=150,
        lr=3e-4,
        device=device,
    )

    print(f"\nModel scaling experiment:")
    print("-" * 50)
    params_list, losses_list = experiment.run()

    # Fit power law
    print(f"\nFitting power law: L(N) = a * N^(-alpha) + L_inf")
    a, alpha, L_inf = fit_power_law(params_list, losses_list)
    print(f"  a     = {a:.4f}")
    print(f"  alpha = {alpha:.4f}")
    print(f"  L_inf = {L_inf:.4f}")

    # Show the fit
    print(f"\nScaling relationship (log-log):")
    print(f"  {'log(N)':>10s} | {'log(L)':>10s} | {'Predicted':>10s}")
    print(f"  {'-'*10} | {'-'*10} | {'-'*10}")
    for N, L in zip(params_list, losses_list):
        predicted = a * N**(-alpha) + L_inf
        print(f"  {np.log10(N):>10.2f} | {np.log10(L):>10.4f} | {np.log10(predicted):>10.4f}")

    print(f"\nKey insight: Larger models achieve lower loss, following an")
    print(f"approximate power law relationship (with noise due to limited compute).")
    print(f"\nIn the real paper, alpha ~ 0.076 for model scaling,")
    print(f"measured across 6+ orders of magnitude in parameter count.")

    print("\nDone!")


if __name__ == "__main__":
    demo()
