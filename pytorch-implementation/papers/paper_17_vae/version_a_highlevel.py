"""
Paper 17: Auto-Encoding Variational Bayes (Kingma & Welling, 2014)
Version A: High-Level PyTorch Implementation (VAE)

Architecture:
    - Encoder: input -> Linear(hidden) -> ReLU -> (Linear(mu), Linear(log_var))
    - Reparameterization: z = mu + std * epsilon, epsilon ~ N(0, I)
    - Decoder: z -> Linear(hidden) -> ReLU -> Linear(output_dim)
    - Loss: ELBO = reconstruction_loss + KL_divergence

Shapes (for 2D points, latent_dim=2):
    Input:     (batch_size, 2)        -- 2D point coordinates
    Encoder:   (batch_size, 2) -> mu (batch_size, 2), log_var (batch_size, 2)
    Latent:    z (batch_size, 2)      -- sampled via reparameterization
    Decoder:   (batch_size, 2) -> reconstructed (batch_size, 2)

Key Insight:
    VAE learns a smooth latent space by enforcing that the posterior
    q(z|x) stays close to a prior p(z) = N(0,I) via KL divergence.
    The reparameterization trick allows gradients to flow through sampling.

Task:
    Learn to generate 2D points from a Gaussian mixture (3 clusters).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from core import set_seed, get_device


# ============================================================================
# Section 1: VAE Model (High-Level)
# ============================================================================

class VAE(nn.Module):
    """
    Variational Autoencoder with fully-connected encoder and decoder.

    Architecture:
        Encoder: x -> h -> (mu, log_var)
        Reparam: z = mu + exp(0.5 * log_var) * eps
        Decoder: z -> h -> x_recon

    Args:
        input_dim: Dimension of input data.
        hidden_dim: Hidden layer size for encoder/decoder.
        latent_dim: Dimension of the latent space z.
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 128, latent_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple:
        """
        Encode input to latent distribution parameters.

        Args:
            x: (batch_size, input_dim)
        Returns:
            mu: (batch_size, latent_dim) - mean of q(z|x)
            log_var: (batch_size, latent_dim) - log variance of q(z|x)
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon.

        This allows gradients to flow through the sampling step.
        During training, epsilon ~ N(0, I).

        Args:
            mu: (batch_size, latent_dim)
            log_var: (batch_size, latent_dim)
        Returns:
            z: (batch_size, latent_dim)
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to reconstruction.

        Args:
            z: (batch_size, latent_dim)
        Returns:
            x_recon: (batch_size, input_dim)
        """
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Full forward pass: encode -> reparameterize -> decode.

        Args:
            x: (batch_size, input_dim)
        Returns:
            x_recon: (batch_size, input_dim)
            mu: (batch_size, latent_dim)
            log_var: (batch_size, latent_dim)
        """
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return x_recon, mu, log_var

    def sample(self, n_samples: int, device: torch.device = None) -> torch.Tensor:
        """
        Generate new samples by decoding random latent vectors from the prior.

        Args:
            n_samples: Number of samples to generate.
            device: Device to generate on.
        Returns:
            samples: (n_samples, input_dim)
        """
        if device is None:
            device = next(self.parameters()).device
        z = torch.randn(n_samples, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decode(z)


# ============================================================================
# Section 2: ELBO Loss
# ============================================================================

def elbo_loss(x_recon, x, mu, log_var):
    """
    Compute the negative ELBO (VAE loss).

    ELBO = E[log p(x|z)] - KL(q(z|x) || p(z))
    We minimize -ELBO = reconstruction_loss + KL_divergence

    Reconstruction: MSE between input and reconstruction
    KL divergence: analytical form for Gaussian q(z|x) vs N(0,I) prior
        KL = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))

    Args:
        x_recon: (batch, input_dim) - reconstructed input
        x: (batch, input_dim) - original input
        mu: (batch, latent_dim) - encoder mean
        log_var: (batch, latent_dim) - encoder log variance

    Returns:
        total_loss: scalar
        recon_loss: scalar (reconstruction component)
        kl_loss: scalar (KL divergence component)
    """
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.size(0)

    # KL divergence (analytical for Gaussians)
    # KL(q(z|x) || N(0,I)) = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)

    total_loss = recon_loss + kl_loss
    return total_loss, recon_loss, kl_loss


# ============================================================================
# Section 3: Data Generation (2D Gaussian Mixture)
# ============================================================================

def generate_gaussian_mixture(n_samples=3000, n_clusters=3, seed=42):
    """
    Generate 2D points from a mixture of Gaussians.

    Each cluster has its own mean (arranged in a circle) and shared covariance.

    Args:
        n_samples: Total number of points.
        n_clusters: Number of Gaussian clusters.
        seed: Random seed.

    Returns:
        points: (n_samples, 2) - 2D coordinates
    """
    set_seed(seed)
    points_per_cluster = n_samples // n_clusters

    all_points = []
    import math
    for i in range(n_clusters):
        # Arrange cluster centers in a circle
        angle = 2 * math.pi * i / n_clusters
        center = torch.tensor([3.0 * math.cos(angle), 3.0 * math.sin(angle)])

        # Generate points around center
        cluster_points = torch.randn(points_per_cluster, 2) * 0.5 + center
        all_points.append(cluster_points)

    points = torch.cat(all_points, dim=0)
    # Shuffle
    perm = torch.randperm(points.size(0))
    return points[perm]


# ============================================================================
# Section 4: Training
# ============================================================================

def train_vae(model, train_loader, epochs=50, lr=1e-3, device=None):
    """Train VAE by minimizing negative ELBO."""
    if device is None:
        device = get_device()

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        for (batch,) in train_loader:
            batch = batch.to(device)
            x_recon, mu, log_var = model(batch)
            loss, recon, kl = elbo_loss(x_recon, batch, mu, log_var)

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
                f"Loss: {total_loss/n:.4f} | "
                f"Recon: {total_recon/n:.4f} | "
                f"KL: {total_kl/n:.4f}"
            )


# ============================================================================
# Section 5: Main Demo
# ============================================================================

def main():
    """
    Demo: Train a VAE on 2D Gaussian mixture data.
    Show reconstruction quality and generation from the prior.
    """
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    print("\n--- Generating 2D Gaussian Mixture Data ---")
    data = generate_gaussian_mixture(n_samples=3000, n_clusters=3)
    print(f"Data shape: {tuple(data.shape)}")
    print(f"Data range: x=[{data[:,0].min():.2f}, {data[:,0].max():.2f}], "
          f"y=[{data[:,1].min():.2f}, {data[:,1].max():.2f}]")

    train_loader = DataLoader(
        TensorDataset(data),
        batch_size=64, shuffle=True,
    )

    # Build VAE
    model = VAE(input_dim=2, hidden_dim=128, latent_dim=2)
    print(f"\nVAE parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Architecture: Encoder(2->128->128->mu,logvar) | Decoder(2->128->128->2)")

    # Train
    print("\n--- Training VAE ---")
    train_vae(model, train_loader, epochs=60, lr=1e-3, device=device)

    # Evaluate reconstruction
    print("\n--- Reconstruction Quality ---")
    model.eval()
    with torch.no_grad():
        sample = data[:10].to(device)
        recon, mu, log_var = model(sample)
        recon_error = F.mse_loss(recon, sample).item()
        print(f"Reconstruction MSE (10 samples): {recon_error:.6f}")

    print("\nSample reconstructions (original -> reconstructed):")
    for i in range(5):
        orig = sample[i].cpu().tolist()
        rec = recon[i].cpu().tolist()
        print(f"  ({orig[0]:6.3f}, {orig[1]:6.3f}) -> ({rec[0]:6.3f}, {rec[1]:6.3f})")

    # Generate new samples
    print("\n--- Generating New Samples from Prior ---")
    generated = model.sample(10, device=device).cpu()
    print("Generated 2D points (from z ~ N(0, I)):")
    for i in range(10):
        pt = generated[i].tolist()
        print(f"  ({pt[0]:6.3f}, {pt[1]:6.3f})")

    # Check latent space
    print("\n--- Latent Space Statistics ---")
    model.eval()
    with torch.no_grad():
        all_mu = []
        for (batch,) in train_loader:
            mu, _ = model.encode(batch.to(device))
            all_mu.append(mu.cpu())
        all_mu = torch.cat(all_mu, dim=0)
    print(f"Latent mean:  ({all_mu[:,0].mean():.3f}, {all_mu[:,1].mean():.3f})")
    print(f"Latent std:   ({all_mu[:,0].std():.3f}, {all_mu[:,1].std():.3f})")
    print("(Should be close to N(0,1) if KL is doing its job)")


if __name__ == "__main__":
    main()
