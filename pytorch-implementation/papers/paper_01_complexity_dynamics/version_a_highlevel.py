"""
Paper 01: Complexity/Dynamics of Computation (Cellular Automata)
Version A: High-Level PyTorch Implementation

Demonstrates how simple local rules generate complex global behavior using
1D Cellular Automata (Rule 30) implemented with PyTorch convolution operations.

Key insight: A single-cell initial condition + trivial local rule (3-neighbor lookup)
produces pseudo-random, high-entropy patterns — complexity emerges from simplicity.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


# ============================================================================
# Section 1: 1D Cellular Automaton via Conv1d
# ============================================================================

class CellularAutomaton1D(nn.Module):
    """
    1D Cellular Automaton using nn.Conv1d to compute neighborhood states.

    A 1D CA with radius-1 neighborhood has 2^3 = 8 possible local configurations.
    Each configuration maps to 0 or 1 via a rule number (0-255).

    For Rule 30 (binary: 00011110):
        111->0, 110->0, 101->0, 100->1, 011->1, 010->1, 001->1, 000->0

    Implementation: Conv1d extracts the 3-cell neighborhood as a base-2 number,
    then a lookup table maps each neighborhood index to the output bit.

    Args:
        rule_number: Wolfram rule number (0-255).
        width: Number of cells in the grid.
    """

    def __init__(self, rule_number: int = 30, width: int = 101):
        super().__init__()
        self.width = width
        self.rule_number = rule_number

        # Build the rule lookup table (8 entries for 3-bit neighborhoods)
        rule_bits = [(rule_number >> i) & 1 for i in range(8)]
        self.register_buffer("rule_table", torch.tensor(rule_bits, dtype=torch.float32))

        # Conv1d kernel to encode neighborhood as base-2 integer: [4, 2, 1]
        # Left cell * 4 + center * 2 + right * 1
        self.neighborhood_conv = nn.Conv1d(1, 1, kernel_size=3, padding=0, bias=False)
        with torch.no_grad():
            self.neighborhood_conv.weight.copy_(
                torch.tensor([[[4.0, 2.0, 1.0]]])
            )
        # Freeze — this is not a learnable operation
        for p in self.neighborhood_conv.parameters():
            p.requires_grad = False

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """
        Advance the CA by one time step.

        Args:
            state: (B, W) binary tensor representing current cell states.
        Returns:
            (B, W) next state.
        """
        B, W = state.shape
        # Wrap boundaries (circular boundary condition)
        padded = torch.cat([state[:, -1:], state, state[:, :1]], dim=1)
        # Shape for conv1d: (B, 1, W+2)
        x = padded.unsqueeze(1)
        # Compute neighborhood indices (B, 1, W)
        indices = self.neighborhood_conv(x).squeeze(1).long()
        # Lookup rule table
        next_state = self.rule_table[indices]
        return next_state

    def run(self, steps: int, initial_state: torch.Tensor | None = None) -> torch.Tensor:
        """
        Run the CA for multiple steps and record history.

        Args:
            steps: Number of time steps to simulate.
            initial_state: (B, W) initial state. If None, uses single center cell.
        Returns:
            (B, steps+1, W) full history tensor.
        """
        if initial_state is None:
            initial_state = torch.zeros(1, self.width)
            initial_state[0, self.width // 2] = 1.0

        device = self.rule_table.device
        state = initial_state.to(device)
        history = [state]

        for _ in range(steps):
            state = self.step(state)
            history.append(state)

        return torch.stack(history, dim=1)


# ============================================================================
# Section 2: Entropy Tracker
# ============================================================================

class EntropyTracker(nn.Module):
    """
    Measures Shannon entropy of binary state vectors over time.

    For a binary vector, entropy H = -p*log2(p) - (1-p)*log2(1-p)
    where p = fraction of 1s. Maximum entropy = 1 bit (p=0.5).

    This quantifies how "complex" or "random" the CA output appears.
    Rule 30 rapidly approaches maximum entropy from a single-cell seed.
    """

    def __init__(self):
        super().__init__()

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy for each time step.

        Args:
            history: (B, T, W) binary CA history.
        Returns:
            (B, T) entropy at each time step.
        """
        # Fraction of 1s at each time step
        p = history.mean(dim=-1).clamp(1e-10, 1 - 1e-10)
        entropy = -p * torch.log2(p) - (1 - p) * torch.log2(1 - p)
        return entropy


# ============================================================================
# Section 3: 2D Diffusion Simulator via Conv2d
# ============================================================================

class DiffusionSimulator(nn.Module):
    """
    Simulates the heat/diffusion equation using 2D convolution.

    The discrete Laplacian for diffusion:
        du/dt = alpha * nabla^2(u)

    Discretized as:
        u(t+1) = u(t) + alpha * (conv(u, laplacian_kernel) )

    The Laplacian kernel is:
        [0,  1, 0]
        [1, -4, 1]
        [0,  1, 0]

    This shows how convolution can model continuous dynamics.

    Args:
        alpha: Diffusion coefficient (stability requires alpha <= 0.25).
        grid_size: Spatial grid dimension.
    """

    def __init__(self, alpha: float = 0.2, grid_size: int = 50):
        super().__init__()
        self.alpha = alpha
        self.grid_size = grid_size

        # Laplacian kernel for 2D diffusion
        laplacian = torch.tensor([[0., 1., 0.],
                                  [1., -4., 1.],
                                  [0., 1., 0.]])
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(laplacian.view(1, 1, 3, 3))
        for p in self.conv.parameters():
            p.requires_grad = False

    def step(self, u: torch.Tensor) -> torch.Tensor:
        """
        One diffusion step: u(t+1) = u(t) + alpha * Laplacian(u).

        Args:
            u: (B, 1, H, W) current temperature field.
        Returns:
            (B, 1, H, W) next state.
        """
        return u + self.alpha * self.conv(u)

    def run(self, steps: int, initial: torch.Tensor | None = None) -> torch.Tensor:
        """
        Simulate diffusion for multiple steps.

        Args:
            steps: Number of time steps.
            initial: (B, 1, H, W) initial condition. If None, uses hot center.
        Returns:
            (B, steps+1, H, W) history of temperature field.
        """
        if initial is None:
            initial = torch.zeros(1, 1, self.grid_size, self.grid_size)
            cx, cy = self.grid_size // 2, self.grid_size // 2
            initial[0, 0, cx-2:cx+2, cy-2:cy+2] = 1.0

        u = initial
        history = [u.squeeze(1)]

        for _ in range(steps):
            u = self.step(u)
            history.append(u.squeeze(1))

        return torch.stack(history, dim=1)


# ============================================================================
# Section 4: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed

    set_seed(42)

    # --- 1D Cellular Automaton (Rule 30) ---
    print("=" * 60)
    print("1D Cellular Automaton — Rule 30")
    print("=" * 60)

    ca = CellularAutomaton1D(rule_number=30, width=81)
    history = ca.run(steps=40)
    print(f"History shape: {history.shape}")  # (1, 41, 81)

    # Measure entropy over time
    tracker = EntropyTracker()
    entropy = tracker(history)
    print(f"Entropy at t=0:  {entropy[0, 0].item():.4f}")
    print(f"Entropy at t=20: {entropy[0, 20].item():.4f}")
    print(f"Entropy at t=40: {entropy[0, 40].item():.4f}")
    print(f"Entropy increases over time: {entropy[0, -1] > entropy[0, 1]}")

    # --- 2D Diffusion ---
    print("\n" + "=" * 60)
    print("2D Diffusion Simulation")
    print("=" * 60)

    diffusion = DiffusionSimulator(alpha=0.2, grid_size=30)
    diff_history = diffusion.run(steps=50)
    print(f"Diffusion history shape: {diff_history.shape}")

    # Entropy of diffusion field should increase (spreads out)
    initial_var = diff_history[:, 0].var().item()
    final_var = diff_history[:, -1].var().item()
    print(f"Initial variance: {initial_var:.6f}")
    print(f"Final variance:   {final_var:.6f}")
    print(f"Heat spreads (variance decreases): {final_var < initial_var}")

    print("\n" + "=" * 60)
    print("Demo complete — complexity emerges from simple rules.")
    print("=" * 60)
