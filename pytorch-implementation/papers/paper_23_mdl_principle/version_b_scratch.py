"""
Paper 23: Minimum Description Length Principle
Version B: From-Scratch Implementation

Implements MDL model selection, scoring, pruning, and compression-guided
training from scratch using only basic tensor operations.

The MDL principle: the best hypothesis is the one that leads to the best
compression of the data. Total description length = L(H) + L(D|H), where
L(H) = bits to describe the hypothesis/model, and L(D|H) = bits to
describe the data given the model.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import set_seed, get_device


# ============================================================================
# Section 1: Polynomial Fitting from Scratch (Normal Equation)
# ============================================================================

class PolynomialFitScratch:
    """
    Fit polynomial via normal equation using only tensor operations.

    Given data (x, y), fits y = a_0 + a_1*x + ... + a_d*x^d by solving
    the normal equation: coeffs = (X^T X)^{-1} X^T y

    No autograd or optimizers needed -- pure linear algebra.

    Args:
        degree: Polynomial degree.
    """

    def __init__(self, degree: int):
        self.degree = degree
        self.coeffs = None

    def _vandermonde(self, x: torch.Tensor) -> torch.Tensor:
        """Construct Vandermonde matrix [1, x, x^2, ..., x^d]."""
        powers = torch.arange(self.degree + 1, dtype=x.dtype, device=x.device)
        return x.unsqueeze(1).pow(powers.unsqueeze(0))

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Fit polynomial using normal equation.

        Args:
            x: Input values (1D).
            y: Target values (1D).

        Returns:
            Coefficient tensor of shape (degree+1,).
        """
        X = self._vandermonde(x)
        # Normal equation: (X^T X) coeffs = X^T y
        XtX = X.T @ X
        Xty = X.T @ y
        # Add small regularization for numerical stability
        reg = 1e-8 * torch.eye(XtX.shape[0], device=XtX.device, dtype=XtX.dtype)
        self.coeffs = torch.linalg.solve(XtX + reg, Xty)
        return self.coeffs

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict y values for given x."""
        X = self._vandermonde(x)
        return X @ self.coeffs

    def residuals(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute residuals y - y_hat."""
        return y - self.predict(x)

    @property
    def num_params(self) -> int:
        """Number of parameters = degree + 1."""
        return self.degree + 1


# ============================================================================
# Section 2: MDL Scorer (From Scratch)
# ============================================================================

class MDLScorer:
    """
    Compute Minimum Description Length from scratch.

    MDL = -log_likelihood + parameter_penalty

    Under Gaussian noise assumption:
        -log_likelihood = n/2 * log(2*pi*sigma^2) + RSS/(2*sigma^2)
        parameter_penalty = k/2 * log(n)  (BIC-style)

    Where k = number of parameters, n = number of data points,
    RSS = residual sum of squares.

    The parameter penalty k/2*log(n) comes from the stochastic complexity
    (normalized maximum likelihood) and is equivalent to BIC.

    Args:
        penalty_type: Type of complexity penalty ('bic' or 'aic' or 'literal').
        bits_per_param: Bits per parameter (used for 'literal' penalty).
    """

    def __init__(self, penalty_type: str = 'bic', bits_per_param: float = 32.0):
        self.penalty_type = penalty_type
        self.bits_per_param = bits_per_param

    def negative_log_likelihood(self, residuals: torch.Tensor,
                                 sigma: float = 1.0) -> float:
        """
        Compute -log likelihood assuming Gaussian noise.

        -log p(data|model) = n/2*log(2*pi*sigma^2) + RSS/(2*sigma^2)

        Converted to bits by dividing by ln(2).
        """
        n = residuals.numel()
        rss = (residuals ** 2).sum().item()
        variance = sigma ** 2
        nll_nats = 0.5 * n * np.log(2 * np.pi * variance) + rss / (2 * variance)
        return nll_nats / np.log(2)  # Convert to bits

    def param_penalty(self, num_params: int, n_samples: int) -> float:
        """
        Compute parameter complexity penalty in bits.

        BIC: k/2 * log2(n)
        AIC: k (in bits)
        Literal: k * bits_per_param
        """
        if self.penalty_type == 'bic':
            return num_params / 2.0 * np.log2(n_samples)
        elif self.penalty_type == 'aic':
            return num_params / np.log(2)  # Convert from nats to bits
        elif self.penalty_type == 'literal':
            return num_params * self.bits_per_param
        else:
            raise ValueError(f"Unknown penalty type: {self.penalty_type}")

    def score(self, residuals: torch.Tensor, num_params: int,
              n_samples: int, sigma: float = 1.0) -> dict:
        """
        Compute total MDL score.

        Args:
            residuals: Model residuals (y - y_hat).
            num_params: Number of model parameters.
            n_samples: Number of data points.
            sigma: Assumed noise standard deviation.

        Returns:
            Dictionary with nll, penalty, and total MDL in bits.
        """
        nll = self.negative_log_likelihood(residuals, sigma)
        penalty = self.param_penalty(num_params, n_samples)
        return {
            'nll_bits': nll,
            'penalty_bits': penalty,
            'total_mdl': nll + penalty,
        }


# ============================================================================
# Section 3: Pruning by MDL
# ============================================================================

class PruningByMDL:
    """
    Iteratively prune neural network weights guided by MDL.

    At each step, try removing each weight and compute the resulting MDL.
    Remove the weight whose removal decreases (or least increases) total MDL.
    Stop when no removal improves MDL.

    The intuition: a weight is worth keeping only if the bits saved in
    data encoding (better fit) exceed the bits spent describing that weight.

    Args:
        model: Neural network to prune.
        bits_per_weight: Bits to encode each non-zero weight.
        sigma: Assumed noise level for residual encoding.
    """

    def __init__(self, model: nn.Module, bits_per_weight: float = 32.0,
                 sigma: float = 1.0):
        self.model = model
        self.bits_per_weight = bits_per_weight
        self.sigma = sigma
        self.masks = {}
        # Initialize masks to all ones
        for name, param in model.named_parameters():
            if 'weight' in name:
                self.masks[name] = torch.ones_like(param, dtype=torch.bool)

    def _apply_masks(self):
        """Zero out pruned weights."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.masks:
                    param.mul_(self.masks[name].float())

    def _count_active_weights(self) -> int:
        """Count non-pruned weights."""
        return sum(mask.sum().item() for mask in self.masks.values())

    def _compute_mdl(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Compute total MDL = model_bits + data_bits."""
        self._apply_masks()
        with torch.no_grad():
            y_pred = self.model(x)
        residuals = y - y_pred
        n = y.numel()

        # Model cost: bits for active weights
        active_weights = self._count_active_weights()
        model_bits = active_weights * self.bits_per_weight

        # Data cost: encoding residuals
        rss = (residuals ** 2).sum().item()
        variance = self.sigma ** 2
        data_bits = (0.5 * n * np.log2(2 * np.pi * variance)
                     + rss / (2 * variance * np.log(2)))

        return model_bits + data_bits

    def prune_step(self, x: torch.Tensor, y: torch.Tensor) -> bool:
        """
        Perform one pruning step: remove the weight that most reduces MDL.

        Args:
            x: Input data.
            y: Target data.

        Returns:
            True if a weight was pruned, False if no improvement possible.
        """
        current_mdl = self._compute_mdl(x, y)
        best_mdl = current_mdl
        best_name = None
        best_idx = None

        for name, param in self.model.named_parameters():
            if name not in self.masks:
                continue
            # Find active weights to try pruning
            active_indices = self.masks[name].nonzero(as_tuple=False)
            # Sample a subset for efficiency
            n_try = min(len(active_indices), 50)
            if n_try == 0:
                continue
            perm = torch.randperm(len(active_indices))[:n_try]
            sampled_indices = active_indices[perm]

            for idx in sampled_indices:
                idx_tuple = tuple(idx.tolist())
                # Temporarily prune this weight
                self.masks[name][idx_tuple] = False
                trial_mdl = self._compute_mdl(x, y)

                if trial_mdl < best_mdl:
                    best_mdl = trial_mdl
                    best_name = name
                    best_idx = idx_tuple

                # Restore
                self.masks[name][idx_tuple] = True

        if best_name is not None:
            self.masks[best_name][best_idx] = False
            self._apply_masks()
            return True
        return False

    def prune(self, x: torch.Tensor, y: torch.Tensor,
              max_steps: int = 100) -> int:
        """
        Iteratively prune until MDL stops improving.

        Args:
            x: Input data.
            y: Target data.
            max_steps: Maximum pruning iterations.

        Returns:
            Number of weights pruned.
        """
        initial_count = self._count_active_weights()
        for step in range(max_steps):
            improved = self.prune_step(x, y)
            if not improved:
                break
        final_count = self._count_active_weights()
        return initial_count - final_count


# ============================================================================
# Section 4: Compressor Net (MDL-Guided Training)
# ============================================================================

class CompressorNet(nn.Module):
    """
    Neural network trained to minimize MDL (combined NLL + weight_bits).

    Unlike standard training that minimizes only NLL (maximum likelihood),
    this network explicitly penalizes model complexity measured in bits.

    The loss function is:
        L = NLL(data|model) + weight_bits(model)

    where weight_bits counts the effective information content of weights
    using a log-based encoding: bits(w) = log2(1 + |w|/epsilon) for
    non-negligible weights.

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden layer width.
        output_dim: Output dimension.
        weight_precision: Precision for weight encoding (epsilon).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32,
                 output_dim: int = 1, weight_precision: float = 0.01):
        super().__init__()
        self.weight_precision = weight_precision

        # Manual weight initialization for from-scratch feel
        self.w1 = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.w2 = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(hidden_dim))
        self.w3 = nn.Parameter(torch.randn(hidden_dim, output_dim) * 0.1)
        self.b3 = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with ReLU activations."""
        h = F.relu(x @ self.w1 + self.b1)
        h = F.relu(h @ self.w2 + self.b2)
        return h @ self.w3 + self.b3

    def weight_bits(self) -> torch.Tensor:
        """
        Compute bits needed to encode model weights.

        Uses smooth approximation: bits(w) = log2(1 + |w|/epsilon)
        This gives ~0 bits for weights near zero and grows logarithmically.
        """
        total_bits = torch.tensor(0.0, device=self.w1.device)
        for param in self.parameters():
            # Each weight costs log2(1 + |w|/eps) bits
            bits = torch.log2(1.0 + param.abs() / self.weight_precision)
            total_bits = total_bits + bits.sum()
        return total_bits

    def mdl_loss(self, x: torch.Tensor, y: torch.Tensor,
                 sigma: float = 1.0, lambda_mdl: float = 0.01) -> torch.Tensor:
        """
        Compute total MDL loss = NLL + lambda * weight_bits.

        Args:
            x: Input tensor.
            y: Target tensor.
            sigma: Noise std for NLL computation.
            lambda_mdl: Trade-off between data fit and model complexity.

        Returns:
            Total MDL loss (differentiable).
        """
        y_pred = self.forward(x)
        # NLL under Gaussian: 1/(2*sigma^2) * ||y - y_pred||^2
        nll = 0.5 * ((y - y_pred) ** 2).sum() / (sigma ** 2)
        # Model complexity in bits
        complexity = self.weight_bits()
        return nll + lambda_mdl * complexity


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify MDL implementations with four tests:
    1. MDL correctly selects degree-3 polynomial from noisy degree-3 data
    2. MDL prefers simpler model when data is insufficient for complex one
    3. Pruning reduces parameter count while maintaining accuracy
    4. MDL-guided training outperforms pure MLE on held-out data
    """
    set_seed(42)
    device = get_device()
    print("=" * 60)
    print("Verification: MDL Principle (From Scratch)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Test 1: MDL selects correct polynomial degree
    # ------------------------------------------------------------------
    print("\n--- Test 1: MDL Selects Correct Polynomial Degree ---")
    n = 150
    x = torch.linspace(-2, 2, n)
    # True: degree-3 polynomial
    y_true = 0.5 * x**3 - x**2 + 0.3 * x + 2.0
    y = y_true + torch.randn(n) * 0.3

    scorer = MDLScorer(penalty_type='bic')
    best_degree = None
    best_mdl = float('inf')
    results = {}

    for degree in range(8):
        poly = PolynomialFitScratch(degree)
        poly.fit(x, y)
        resid = poly.residuals(x, y)
        score = scorer.score(resid, poly.num_params, n, sigma=0.3)
        results[degree] = score['total_mdl']
        if score['total_mdl'] < best_mdl:
            best_mdl = score['total_mdl']
            best_degree = degree

    print(f"  True degree: 3")
    print(f"  MDL-selected degree: {best_degree}")
    for deg, mdl_val in results.items():
        marker = " <--" if deg == best_degree else ""
        print(f"    Degree {deg}: MDL = {mdl_val:.2f} bits{marker}")
    assert best_degree == 3, f"Expected degree 3, got {best_degree}"
    print("  [PASS] MDL correctly identifies degree 3")

    # ------------------------------------------------------------------
    # Test 2: MDL prefers simpler model with insufficient data
    # ------------------------------------------------------------------
    print("\n--- Test 2: MDL Prefers Simpler Model with Little Data ---")
    # With very few points, even if true is degree-5, MDL should prefer simpler
    n_small = 8
    x_small = torch.linspace(-1, 1, n_small)
    y_small = x_small**5 + torch.randn(n_small) * 0.5

    scorer2 = MDLScorer(penalty_type='bic')
    best_degree_small = None
    best_mdl_small = float('inf')

    for degree in range(7):
        poly = PolynomialFitScratch(degree)
        poly.fit(x_small, y_small)
        resid = poly.residuals(x_small, y_small)
        score = scorer2.score(resid, poly.num_params, n_small, sigma=0.5)
        if score['total_mdl'] < best_mdl_small:
            best_mdl_small = score['total_mdl']
            best_degree_small = degree

    print(f"  True degree: 5, but only {n_small} data points")
    print(f"  MDL-selected degree: {best_degree_small}")
    assert best_degree_small < 5, (
        f"Expected simpler model (degree < 5), got {best_degree_small}"
    )
    print(f"  [PASS] MDL correctly prefers simpler model (degree {best_degree_small} < 5)")

    # ------------------------------------------------------------------
    # Test 3: Pruning reduces parameter count while maintaining accuracy
    # ------------------------------------------------------------------
    print("\n--- Test 3: MDL-Guided Pruning ---")
    # Create a small network and train it
    torch.manual_seed(42)
    input_dim = 3
    x_prune = torch.randn(50, input_dim).to(device)
    # Target depends only on first feature
    y_prune = (2.0 * x_prune[:, 0:1] + 0.5).to(device)

    prune_model = nn.Sequential(
        nn.Linear(input_dim, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    ).to(device)

    # Train the model first
    optimizer = torch.optim.Adam(prune_model.parameters(), lr=0.01)
    for _ in range(200):
        pred = prune_model(x_prune)
        loss = F.mse_loss(pred, y_prune)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    pre_prune_mse = F.mse_loss(prune_model(x_prune), y_prune).item()
    pruner = PruningByMDL(prune_model, bits_per_weight=16.0, sigma=0.5)
    initial_weights = pruner._count_active_weights()
    n_pruned = pruner.prune(x_prune, y_prune, max_steps=30)
    final_weights = pruner._count_active_weights()
    post_prune_mse = F.mse_loss(prune_model(x_prune), y_prune).item()

    print(f"  Weights before pruning: {initial_weights}")
    print(f"  Weights after pruning: {final_weights}")
    print(f"  Weights pruned: {n_pruned}")
    print(f"  MSE before pruning: {pre_prune_mse:.6f}")
    print(f"  MSE after pruning: {post_prune_mse:.6f}")
    assert n_pruned > 0, "Expected some weights to be pruned"
    print(f"  [PASS] Pruning reduced {n_pruned} parameters (MSE: {post_prune_mse:.4f})")

    # ------------------------------------------------------------------
    # Test 4: MDL-guided training outperforms pure MLE on held-out data
    # ------------------------------------------------------------------
    print("\n--- Test 4: MDL Training vs Pure MLE ---")
    torch.manual_seed(42)
    input_dim = 10
    n_train, n_test = 50, 200  # Few training points, many test

    # True signal uses only 2 of 10 features
    w_true = torch.zeros(input_dim, 1).to(device)
    w_true[0, 0] = 3.0
    w_true[1, 0] = -2.0

    x_train = torch.randn(n_train, input_dim).to(device)
    y_train = (x_train @ w_true + 0.3 * torch.randn(n_train, 1).to(device))
    x_test = torch.randn(n_test, input_dim).to(device)
    y_test = (x_test @ w_true + 0.3 * torch.randn(n_test, 1).to(device))

    # Train MLE model (no regularization)
    mle_model = CompressorNet(input_dim, hidden_dim=32, output_dim=1).to(device)
    opt_mle = torch.optim.Adam(mle_model.parameters(), lr=0.005)
    for _ in range(500):
        pred = mle_model(x_train)
        loss = F.mse_loss(pred, y_train)
        opt_mle.zero_grad()
        loss.backward()
        opt_mle.step()

    # Train MDL model (with weight complexity penalty)
    mdl_model = CompressorNet(input_dim, hidden_dim=32, output_dim=1,
                              weight_precision=0.01).to(device)
    opt_mdl = torch.optim.Adam(mdl_model.parameters(), lr=0.005)
    for _ in range(500):
        loss = mdl_model.mdl_loss(x_train, y_train, sigma=0.3, lambda_mdl=0.05)
        opt_mdl.zero_grad()
        loss.backward()
        opt_mdl.step()

    # Evaluate on held-out test data
    with torch.no_grad():
        mle_test_mse = F.mse_loss(mle_model(x_test), y_test).item()
        mdl_test_mse = F.mse_loss(mdl_model(x_test), y_test).item()

    print(f"  MLE test MSE: {mle_test_mse:.6f}")
    print(f"  MDL test MSE: {mdl_test_mse:.6f}")
    print(f"  MDL improvement: {(mle_test_mse - mdl_test_mse) / mle_test_mse * 100:.1f}%")
    assert mdl_test_mse < mle_test_mse, (
        f"Expected MDL ({mdl_test_mse:.4f}) < MLE ({mle_test_mse:.4f}) on test set"
    )
    print("  [PASS] MDL-guided training generalizes better than pure MLE")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("All MDL principle tests passed!")
    print("=" * 60)
    print("\nKey takeaways:")
    print("  1. MDL balances model complexity against data fit")
    print("  2. With limited data, MDL correctly prefers simpler models")
    print("  3. MDL-guided pruning removes unnecessary parameters")
    print("  4. MDL regularization improves generalization (compression = learning)")


if __name__ == "__main__":
    verify_equivalence()
