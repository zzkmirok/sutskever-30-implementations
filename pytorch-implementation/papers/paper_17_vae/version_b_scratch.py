"""
Paper 17: Auto-Encoding Variational Bayes (Kingma & Welling, 2014)
Version B: From-Scratch Implementation

Architecture (built from nn.Linear/nn.Module):
    - Encoder: Linear layers -> mu, log_var (explicit parameter networks)
    - Reparameterization trick: z = mu + exp(0.5 * log_var) * epsilon
    - Decoder: Linear layers -> reconstruction
    - ELBO loss = reconstruction_loss + KL_divergence (computed manually)

Shapes (2D point generation, latent_dim=2):
    Input:      (batch, 2)
    Encoder h:  (batch, 128)
    mu:         (batch, 2)
    log_var:    (batch, 2)
    z:          (batch, 2)   -- sampled via reparameterization
    Decoder h:  (batch, 128)
    Output:     (batch, 2)   -- reconstructed point

Key Insight:
    The VAE objective decomposes into:
    - Reconstruction term: how well does the decoder recreate input from z?
    - KL term: how close is q(z|x) to the prior N(0,I)?
    The reparameterization trick (z = mu + std * eps) makes the sampling
    differentiable, enabling end-to-end training with backprop.

Task:
    2D point generation - reconstruct 2D Gaussian mixtures.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from core import set_seed, get_device


# ============================================================================
# Section 1: Encoder (from scratch)
# ============================================================================

class EncoderScratch(nn.Module):
    """
    VAE Encoder: maps input x to parameters of the approximate posterior q(z|x).

    Architecture: x -> Linear -> ReLU -> Linear -> ReLU -> (fc_mu, fc_log_var)

    The output is NOT a single point in latent space, but the parameters
    (mu, log_var) of a Gaussian distribution from which z will be sampled.

    Args:
        input_dim: Dimension of input data.
        hidden_dim: Hidden layer size.
        latent_dim: Dimension of latent space.
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 128, latent_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Encode input to distribution parameters.

        Args:
            x: (batch, input_dim)
        Returns:
            mu: (batch, latent_dim)
            log_var: (batch, latent_dim)
        """
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var


# ============================================================================
# Section 2: Reparameterization Trick
# ============================================================================

def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """
    Reparameterization trick for VAE.

    Instead of sampling z ~ N(mu, sigma^2), we compute:
        z = mu + sigma * epsilon, where epsilon ~ N(0, I)

    This makes the sampling operation differentiable with respect to mu and sigma,
    because the randomness is "externalized" into epsilon.

    Args:
        mu: (batch, latent_dim) - mean of q(z|x)
        log_var: (batch, latent_dim) - log variance of q(z|x)

    Returns:
        z: (batch, latent_dim) - sampled latent vector
    """
    # Convert log variance to standard deviation
    std = torch.exp(0.5 * log_var)  # (batch, latent_dim)

    # Sample epsilon from standard normal
    eps = torch.randn_like(std)  # (batch, latent_dim)

    # Reparameterized sample
    z = mu + std * eps
    return z


# ============================================================================
# Section 3: Decoder (from scratch)
# ============================================================================

class DecoderScratch(nn.Module):
    """
    VAE Decoder: maps latent vector z back to data space.

    Architecture: z -> Linear -> ReLU -> Linear -> ReLU -> Linear -> x_recon

    Args:
        latent_dim: Dimension of latent space.
        hidden_dim: Hidden layer size.
        output_dim: Dimension of reconstructed output.
    """

    def __init__(self, latent_dim: int = 2, hidden_dim: int = 128, output_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to data space.

        Args:
            z: (batch, latent_dim)
        Returns:
            x_recon: (batch, output_dim)
        """
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        x_recon = self.fc_out(h)
        return x_recon


# ============================================================================
# Section 4: Complete VAE (from scratch)
# ============================================================================

class VAEScratch(nn.Module):
    """
    Complete Variational Autoencoder assembled from scratch components.

    Training procedure:
    1. Encode x -> (mu, log_var)
    2. Sample z via reparameterization: z = mu + std * eps
    3. Decode z -> x_recon
    4. Compute ELBO loss = reconstruction_loss + KL_divergence

    Args:
        input_dim: Data dimension.
        hidden_dim: Hidden layer size.
        latent_dim: Latent space dimension.
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 128, latent_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.encoder = EncoderScratch(input_dim, hidden_dim, latent_dim)
        self.decoder = DecoderScratch(latent_dim, hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Full VAE forward pass.

        Args:
            x: (batch, input_dim)
        Returns:
            x_recon: (batch, input_dim)
            mu: (batch, latent_dim)
            log_var: (batch, latent_dim)
        """
        mu, log_var = self.encoder(x)
        z = reparameterize(mu, log_var)
        x_recon = self.decoder(z)
        return x_recon, mu, log_var

    def sample(self, n_samples: int, device: torch.device = None) -> torch.Tensor:
        """
        Generate samples from the learned distribution.

        Sample z from the prior p(z) = N(0, I), then decode.

        Args:
            n_samples: Number of samples.
            device: Device.
        Returns:
            generated: (n_samples, input_dim)
        """
        if device is None:
            device = next(self.parameters()).device
        z = torch.randn(n_samples, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decoder(z)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct input (encode then decode, using mean of q(z|x)).

        Args:
            x: (batch, input_dim)
        Returns:
            x_recon: (batch, input_dim)
        """
        mu, log_var = self.encoder(x)
        # Use mean (no sampling noise) for clean reconstruction
        return self.decoder(mu)


# ============================================================================
# Section 5: ELBO Loss (computed manually)
# ============================================================================

def compute_elbo_loss(x_recon, x, mu, log_var):
    """
    Compute the negative Evidence Lower Bound (ELBO).

    Negative ELBO = -E_q[log p(x|z)] + KL(q(z|x) || p(z))

    Components:
    1. Reconstruction loss: E_q[log p(x|z)]
       - For continuous data with Gaussian decoder: proportional to MSE
       - reconstruction_loss = ||x - x_recon||^2 / (2 * sigma^2)
       - We use sum of squared errors (simplified)

    2. KL divergence: KL(N(mu, sigma^2) || N(0, I))
       - Analytical: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
       - Per-sample, summed over latent dimensions

    Args:
        x_recon: (batch, input_dim) - decoder output
        x: (batch, input_dim) - original input
        mu: (batch, latent_dim) - encoder mean
        log_var: (batch, latent_dim) - encoder log variance

    Returns:
        total_loss: scalar (averaged over batch)
        recon_loss: scalar
        kl_loss: scalar
    """
    batch_size = x.size(0)

    # Reconstruction loss: sum of squared errors, averaged over batch
    # This is the negative log-likelihood under a Gaussian decoder
    recon_loss = torch.sum((x_recon - x).pow(2)) / batch_size

    # KL divergence: analytical formula for Gaussian q vs Gaussian prior
    # KL = -0.5 * sum_j (1 + log(sigma_j^2) - mu_j^2 - sigma_j^2)
    # where log_var = log(sigma^2)
    kl_loss = -0.5 * torch.sum(
        1 + log_var - mu.pow(2) - log_var.exp()
    ) / batch_size

    total_loss = recon_loss + kl_loss
    return total_loss, recon_loss, kl_loss


# ============================================================================
# Section 6: Data Generation (2D Gaussian Mixture)
# ============================================================================

def generate_gaussian_mixture(n_samples=3000, n_clusters=3, std=0.5, seed=42):
    """
    Generate 2D points from a mixture of Gaussians.

    Cluster centers are evenly spaced on a circle of radius 3.

    Args:
        n_samples: Total number of points.
        n_clusters: Number of mixture components.
        std: Standard deviation of each cluster.
        seed: Random seed.

    Returns:
        points: (n_samples, 2)
    """
    set_seed(seed)
    points_per_cluster = n_samples // n_clusters
    all_points = []

    for i in range(n_clusters):
        angle = 2 * math.pi * i / n_clusters
        center = torch.tensor([3.0 * math.cos(angle), 3.0 * math.sin(angle)])
        cluster = torch.randn(points_per_cluster, 2) * std + center
        all_points.append(cluster)

    points = torch.cat(all_points, dim=0)
    perm = torch.randperm(points.size(0))
    return points[perm]


# ============================================================================
# Section 7: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify the from-scratch VAE implementation:
    1. Check all component shapes
    2. Verify reparameterization produces correct statistics
    3. Verify KL divergence formula
    4. Verify the model can overfit (reconstruct) a small batch
    """
    print("=" * 60)
    print("VERIFICATION: VAE (from scratch)")
    print("=" * 60)

    set_seed(42)
    device = get_device()

    batch_size = 16
    input_dim = 2
    hidden_dim = 64
    latent_dim = 2

    # Test 1: Shape verification
    print("\n[Test 1] Component shapes...")

    encoder = EncoderScratch(input_dim, hidden_dim, latent_dim).to(device)
    x = torch.randn(batch_size, input_dim, device=device)
    mu, log_var = encoder(x)
    assert mu.shape == (batch_size, latent_dim)
    assert log_var.shape == (batch_size, latent_dim)
    print(f"  Encoder: input {tuple(x.shape)} -> mu {tuple(mu.shape)}, log_var {tuple(log_var.shape)}  PASS")

    z = reparameterize(mu, log_var)
    assert z.shape == (batch_size, latent_dim)
    print(f"  Reparameterize: -> z {tuple(z.shape)}  PASS")

    decoder = DecoderScratch(latent_dim, hidden_dim, input_dim).to(device)
    x_recon = decoder(z)
    assert x_recon.shape == (batch_size, input_dim)
    print(f"  Decoder: z {tuple(z.shape)} -> x_recon {tuple(x_recon.shape)}  PASS")

    model = VAEScratch(input_dim, hidden_dim, latent_dim).to(device)
    x_recon, mu, log_var = model(x)
    assert x_recon.shape == x.shape
    print(f"  Full model: input {tuple(x.shape)} -> recon {tuple(x_recon.shape)}  PASS")

    # Test 2: Reparameterization statistics
    print("\n[Test 2] Reparameterization statistics...")
    mu_test = torch.zeros(10000, 2)
    log_var_test = torch.zeros(10000, 2)  # var = 1, so std = 1
    z_samples = reparameterize(mu_test, log_var_test)

    z_mean = z_samples.mean(dim=0)
    z_std = z_samples.std(dim=0)
    assert (z_mean.abs() < 0.1).all(), f"Mean should be ~0, got {z_mean}"
    assert ((z_std - 1.0).abs() < 0.1).all(), f"Std should be ~1, got {z_std}"
    print(f"  z ~ N(0,I): mean={z_mean.tolist()}, std={z_std.tolist()}  PASS")

    # With non-zero mu and log_var
    mu_test = torch.full((10000, 2), 3.0)
    log_var_test = torch.full((10000, 2), math.log(4.0))  # var=4, std=2
    z_samples = reparameterize(mu_test, log_var_test)
    z_mean = z_samples.mean(dim=0)
    z_std = z_samples.std(dim=0)
    assert ((z_mean - 3.0).abs() < 0.1).all(), f"Mean should be ~3, got {z_mean}"
    assert ((z_std - 2.0).abs() < 0.1).all(), f"Std should be ~2, got {z_std}"
    print(f"  z ~ N(3, 4): mean={z_mean.tolist()}, std={z_std.tolist()}  PASS")

    # Test 3: KL divergence formula
    print("\n[Test 3] KL divergence computation...")

    # KL(N(0,1) || N(0,1)) should be 0
    mu_zero = torch.zeros(100, 2)
    log_var_zero = torch.zeros(100, 2)
    x_dummy = torch.zeros(100, 2)
    _, _, kl = compute_elbo_loss(x_dummy, x_dummy, mu_zero, log_var_zero)
    assert kl.abs() < 1e-5, f"KL(N(0,1)||N(0,1)) should be 0, got {kl:.6f}"
    print(f"  KL(N(0,1) || N(0,1)) = {kl.item():.6f} (expected ~0)  PASS")

    # KL(N(1, 1) || N(0, 1)) should be 0.5
    mu_one = torch.ones(100, 2)
    log_var_zero = torch.zeros(100, 2)
    _, _, kl = compute_elbo_loss(x_dummy, x_dummy, mu_one, log_var_zero)
    # Per dim: 0.5*(1 + 0 - 1 - 1) = -0.5, so KL = 0.5 per dim, 1.0 total for 2 dims
    expected_kl = 1.0  # 0.5 per dimension * 2 dimensions
    assert abs(kl.item() - expected_kl) < 1e-4, f"Expected KL={expected_kl}, got {kl:.6f}"
    print(f"  KL(N(1,1) || N(0,1)) = {kl.item():.4f} (expected {expected_kl})  PASS")

    # Test 4: Overfit a small batch
    print("\n[Test 4] Overfit small batch (reconstruction)...")
    model = VAEScratch(input_dim=2, hidden_dim=128, latent_dim=2).to(device)
    x_small = torch.randn(20, 2, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(500):
        x_recon, mu, log_var = model(x_small)
        loss, recon, kl = compute_elbo_loss(x_recon, x_small, mu, log_var)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 200 == 0:
            print(f"    Epoch {epoch+1}: total={loss.item():.4f}, recon={recon.item():.4f}, kl={kl.item():.4f}")

    model.eval()
    with torch.no_grad():
        x_recon, _, _ = model(x_small)
        final_mse = F.mse_loss(x_recon, x_small).item()
    assert final_mse < 0.5, f"Expected MSE < 0.5 after overfit, got {final_mse:.4f}"
    print(f"  Final reconstruction MSE: {final_mse:.6f}  PASS")

    # Test 5: Generation
    print("\n[Test 5] Sample generation from prior...")
    samples = model.sample(100, device=device)
    assert samples.shape == (100, 2)
    print(f"  Generated {samples.shape[0]} points with shape {tuple(samples.shape)}  PASS")
    print(f"  Sample mean: ({samples[:,0].mean():.3f}, {samples[:,1].mean():.3f})")
    print(f"  Sample std:  ({samples[:,0].std():.3f}, {samples[:,1].std():.3f})")

    print("\n" + "=" * 60)
    print("ALL VERIFICATION TESTS PASSED")
    print("=" * 60)


# ============================================================================
# Section 8: Main Demo
# ============================================================================

def main():
    """
    Train a from-scratch VAE on 2D Gaussian mixture data.
    Demonstrate reconstruction and generation.
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    # Generate data
    print("\n--- Generating 2D Gaussian Mixture (3 clusters) ---")
    data = generate_gaussian_mixture(n_samples=3000, n_clusters=3, std=0.5)
    print(f"Data shape: {tuple(data.shape)}")
    print(f"Data stats: mean=({data[:,0].mean():.3f}, {data[:,1].mean():.3f}), "
          f"std=({data[:,0].std():.3f}, {data[:,1].std():.3f})")

    train_loader = DataLoader(TensorDataset(data), batch_size=64, shuffle=True)

    # Build model
    model = VAEScratch(input_dim=2, hidden_dim=128, latent_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\nVAE (from scratch): {sum(p.numel() for p in model.parameters()):,} parameters")
    print("Encoder: Linear(2->128) -> ReLU -> Linear(128->128) -> ReLU -> mu(128->2), logvar(128->2)")
    print("Decoder: Linear(2->128) -> ReLU -> Linear(128->128) -> ReLU -> Linear(128->2)")

    # Train
    print("\n--- Training ---")
    for epoch in range(80):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        for (batch,) in train_loader:
            batch = batch.to(device)
            x_recon, mu, log_var = model(batch)
            loss, recon, kl = compute_elbo_loss(x_recon, batch, mu, log_var)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()

        n = len(train_loader)
        if (epoch + 1) % 10 == 0:
            print(
                f"  Epoch {epoch+1:3d} | "
                f"ELBO: {total_loss/n:.4f} | "
                f"Recon: {total_recon/n:.4f} | "
                f"KL: {total_kl/n:.4f}"
            )

    # Evaluation
    print("\n--- Reconstruction Quality ---")
    model.eval()
    with torch.no_grad():
        sample = data[:10].to(device)
        recon = model.reconstruct(sample)
        mse = F.mse_loss(recon, sample).item()
    print(f"Reconstruction MSE (using mean of q(z|x)): {mse:.6f}")

    print("\nOriginal -> Reconstructed:")
    for i in range(5):
        orig = sample[i].cpu().tolist()
        rec = recon[i].cpu().tolist()
        print(f"  ({orig[0]:6.3f}, {orig[1]:6.3f}) -> ({rec[0]:6.3f}, {rec[1]:6.3f})")

    # Generation
    print("\n--- Generation from Prior z ~ N(0, I) ---")
    generated = model.sample(20, device=device).cpu()
    print(f"Generated {generated.shape[0]} points:")
    for i in range(10):
        pt = generated[i].tolist()
        print(f"  ({pt[0]:6.3f}, {pt[1]:6.3f})")

    # Latent space analysis
    print("\n--- Latent Space Analysis ---")
    with torch.no_grad():
        all_mu = []
        all_z = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            mu, log_var = model.encoder(batch)
            z = reparameterize(mu, log_var)
            all_mu.append(mu.cpu())
            all_z.append(z.cpu())
        all_mu = torch.cat(all_mu, dim=0)
        all_z = torch.cat(all_z, dim=0)

    print(f"Posterior mean (mu) stats:")
    print(f"  Mean:  ({all_mu[:,0].mean():.3f}, {all_mu[:,1].mean():.3f})")
    print(f"  Std:   ({all_mu[:,0].std():.3f}, {all_mu[:,1].std():.3f})")
    print(f"Latent samples (z) stats:")
    print(f"  Mean:  ({all_z[:,0].mean():.3f}, {all_z[:,1].mean():.3f})")
    print(f"  Std:   ({all_z[:,0].std():.3f}, {all_z[:,1].std():.3f})")
    print("\nThe KL term pushes the latent space toward N(0,I),")
    print("balancing reconstruction fidelity with latent regularity.")


if __name__ == "__main__":
    verify_equivalence()
    print("\n\n")
    main()
