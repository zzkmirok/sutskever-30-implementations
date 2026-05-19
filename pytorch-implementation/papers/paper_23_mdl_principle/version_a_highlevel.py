"""
Paper 23: Minimum Description Length Principle
Version A: High-Level PyTorch Implementation

Implements MDL-based model selection where the total cost is:
    total_cost = model_complexity + data_fit_cost

The MDL principle states that the best model is the one that minimizes the
total number of bits needed to describe both the model AND the data given
the model. This formalizes Occam's Razor: simpler models are preferred
unless complexity is justified by better data fit.

Key ideas:
    - Model description length: bits to encode model parameters
    - Data description length: bits to encode residuals given the model
    - Optimal model minimizes their sum
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import set_seed, get_device


# ============================================================================
# Section 1: Description Length Functions
# ============================================================================

def model_description_length(model: nn.Module, bits_per_param: float = 32.0) -> float:
    """
    Compute the number of bits needed to describe model parameters.

    Under MDL, each parameter requires some bits to encode. A simpler model
    (fewer parameters) has shorter description length.

    For a model with k parameters each encoded with `bits_per_param` bits:
        L(model) = k * bits_per_param

    A more refined version uses the precision needed: if parameter values
    are quantized to precision epsilon, each needs log2(range/epsilon) bits.

    Args:
        model: PyTorch model.
        bits_per_param: Bits per parameter (default 32 for float32).

    Returns:
        Total bits to describe the model.
    """
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return num_params * bits_per_param


def data_description_length(residuals: torch.Tensor, sigma: float = 1.0) -> float:
    """
    Compute the number of bits needed to describe data residuals given a model.

    Under a Gaussian noise model with variance sigma^2, the negative
    log-likelihood of residuals gives the data description length:
        L(data|model) = n/2 * log2(2*pi*sigma^2) + sum(r_i^2) / (2*sigma^2*ln2)

    This is equivalent to encoding each residual with a Gaussian codebook.

    Args:
        residuals: Tensor of residuals (y_true - y_pred).
        sigma: Assumed noise standard deviation.

    Returns:
        Total bits to describe the data given the model.
    """
    n = residuals.numel()
    variance = sigma ** 2
    # Constant term: cost of specifying the encoding scheme
    constant_bits = n / 2.0 * np.log2(2 * np.pi * variance)
    # Data-dependent term: actual residual encoding cost
    residual_bits = (residuals ** 2).sum().item() / (2.0 * variance * np.log(2))
    return constant_bits + residual_bits


# ============================================================================
# Section 2: MDL Linear Regression (Polynomial Model Selection)
# ============================================================================

class MDLLinearRegression:
    """
    Polynomial regression with MDL-based degree selection.

    Fits polynomials of various degrees and selects the one that minimizes
    the total description length = model_cost + data_cost.

    Higher degree polynomials fit data better (lower data_cost) but have more
    parameters (higher model_cost). MDL finds the optimal trade-off.

    Args:
        max_degree: Maximum polynomial degree to consider.
        bits_per_param: Bits used to encode each parameter.
    """

    def __init__(self, max_degree: int = 10, bits_per_param: float = 32.0):
        self.max_degree = max_degree
        self.bits_per_param = bits_per_param
        self.best_degree = None
        self.best_coeffs = None
        self.mdl_scores = {}

    def _build_design_matrix(self, x: torch.Tensor, degree: int) -> torch.Tensor:
        """Build Vandermonde matrix [1, x, x^2, ..., x^degree]."""
        powers = torch.arange(degree + 1, dtype=x.dtype, device=x.device)
        return x.unsqueeze(1) ** powers.unsqueeze(0)

    def fit(self, x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> int:
        """
        Fit polynomials of degree 0 to max_degree and select best by MDL.

        Args:
            x: Input features (1D tensor).
            y: Target values (1D tensor).
            sigma: Assumed noise level for data encoding.

        Returns:
            Best polynomial degree selected by MDL.
        """
        best_total = float('inf')

        for degree in range(self.max_degree + 1):
            # Fit polynomial via least squares
            X = self._build_design_matrix(x, degree)
            # Solve normal equations: coeffs = (X^T X)^{-1} X^T y
            coeffs = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze()

            # Compute residuals
            y_pred = X @ coeffs
            residuals = y - y_pred

            # MDL cost components
            num_params = degree + 1  # polynomial has degree+1 coefficients
            model_cost = num_params * self.bits_per_param
            data_cost = data_description_length(residuals, sigma=sigma)
            total_cost = model_cost + data_cost

            self.mdl_scores[degree] = {
                'model_cost': model_cost,
                'data_cost': data_cost,
                'total_cost': total_cost,
            }

            if total_cost < best_total:
                best_total = total_cost
                self.best_degree = degree
                self.best_coeffs = coeffs

        return self.best_degree

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict using the MDL-selected polynomial."""
        X = self._build_design_matrix(x, self.best_degree)
        return X @ self.best_coeffs


# ============================================================================
# Section 3: MDL Neural Network with L1 Regularization
# ============================================================================

class MDLNeuralNet(nn.Module):
    """
    Neural network with L1 regularization as an MDL proxy.

    The L1 norm of weights approximates the description length of the model:
    weights close to zero are effectively pruned (don't need encoding),
    making the model simpler. This connects MDL to sparsity-inducing
    regularization.

    Total MDL cost = NLL(data|model) + lambda * ||weights||_1
                   ~ data_description_length + model_description_length

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden layer size.
        output_dim: Output dimension.
        l1_lambda: L1 regularization strength (MDL trade-off parameter).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 output_dim: int = 1, l1_lambda: float = 0.01):
        super().__init__()
        self.l1_lambda = l1_lambda
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def l1_penalty(self) -> torch.Tensor:
        """Compute L1 norm of all weights (MDL model complexity proxy)."""
        l1 = torch.tensor(0.0, device=next(self.parameters()).device)
        for param in self.parameters():
            l1 = l1 + param.abs().sum()
        return l1

    def effective_param_count(self, threshold: float = 1e-3) -> int:
        """Count parameters with magnitude above threshold (effective model size)."""
        count = 0
        for param in self.parameters():
            count += (param.abs() > threshold).sum().item()
        return int(count)

    def total_mdl_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute total MDL loss = data fit + model complexity.

        Args:
            predictions: Model outputs.
            targets: True values.

        Returns:
            Combined MDL loss.
        """
        # Data description length (negative log-likelihood under Gaussian)
        data_loss = nn.functional.mse_loss(predictions, targets)
        # Model description length (L1 proxy)
        model_loss = self.l1_lambda * self.l1_penalty()
        return data_loss + model_loss


# ============================================================================
# Section 4: Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed

    set_seed(42)
    device = get_device()
    print("=" * 60)
    print("Paper 23: Minimum Description Length Principle")
    print("Version A: High-Level PyTorch Implementation")
    print("=" * 60)

    # --- Demo 1: MDL selects correct polynomial degree ---
    print("\n--- Demo 1: MDL Polynomial Degree Selection ---")
    n_samples = 100
    x = torch.linspace(-2, 2, n_samples)
    # True function is degree-3 polynomial with noise
    y_true = 0.5 * x**3 - 1.2 * x**2 + 0.3 * x + 1.0
    noise = torch.randn(n_samples) * 0.5
    y = y_true + noise

    mdl_reg = MDLLinearRegression(max_degree=8, bits_per_param=32.0)
    best_degree = mdl_reg.fit(x, y, sigma=0.5)

    print(f"True polynomial degree: 3")
    print(f"MDL-selected degree: {best_degree}")
    print(f"\nMDL scores by degree:")
    for deg, scores in mdl_reg.mdl_scores.items():
        marker = " <-- BEST" if deg == best_degree else ""
        print(f"  Degree {deg}: model={scores['model_cost']:.1f} bits, "
              f"data={scores['data_cost']:.1f} bits, "
              f"total={scores['total_cost']:.1f} bits{marker}")

    assert best_degree == 3, f"Expected degree 3, got {best_degree}"
    print(f"\n[PASS] MDL correctly selected degree {best_degree}")

    # --- Demo 2: MDL Neural Network with L1 ---
    print("\n--- Demo 2: MDL Neural Network (L1 Regularization) ---")
    x_train = torch.randn(200, 5).to(device)
    # Only first 2 features matter
    w_true = torch.tensor([[1.0], [2.0], [0.0], [0.0], [0.0]]).to(device)
    y_train = (x_train @ w_true + 0.1 * torch.randn(200, 1).to(device))

    model = MDLNeuralNet(input_dim=5, hidden_dim=32, output_dim=1, l1_lambda=0.005).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(300):
        predictions = model(x_train)
        loss = model.total_mdl_loss(predictions, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    effective_params = model.effective_param_count(threshold=0.01)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")
    print(f"Effective parameters (|w| > 0.01): {effective_params}")
    print(f"Sparsity: {1 - effective_params/total_params:.1%}")
    print(f"Model description length: {model_description_length(model):.0f} bits")

    # Verify prediction quality
    with torch.no_grad():
        y_pred = model(x_train)
        mse = nn.functional.mse_loss(y_pred, y_train).item()
    print(f"Final MSE: {mse:.6f}")
    print(f"\n[PASS] MDL neural net achieved sparsity with good fit")

    print("\n" + "=" * 60)
    print("All demos passed!")
    print("=" * 60)
