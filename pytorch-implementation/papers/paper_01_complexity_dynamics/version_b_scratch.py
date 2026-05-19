"""
Paper 01: Complexity/Dynamics of Computation (Cellular Automata)
Version B: From-Scratch Implementation

Implements 1D cellular automata, entropy computation, 2D diffusion, and
complexity measurement entirely from tensor operations — no nn.Conv1d/Conv2d.

Shows the raw mechanics: rule lookup via indexing, entropy via log,
diffusion via explicit finite differences, complexity via compression ratio.
"""
import sys
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import set_seed, get_device


# ============================================================================
# Section 1: Cellular Automaton from Scratch
# ============================================================================

class CellularAutomatonScratch:
    """
    1D Cellular Automaton computed via explicit tensor indexing (no Conv1d).

    For a radius-1 CA, each cell's next state depends on itself and its
    two neighbors. The 3-bit neighborhood [left, center, right] is interpreted
    as an integer index (0-7) into the rule table.

    Implementation:
        1. Pad state with circular boundaries.
        2. Extract left, center, right slices.
        3. Compute index = left*4 + center*2 + right.
        4. Index into rule table to get next state.

    Args:
        rule_number: Wolfram rule number (0-255).
        width: Number of cells.
    """

    def __init__(self, rule_number: int = 30, width: int = 101):
        self.width = width
        self.rule_number = rule_number
        # Build lookup table: rule_table[i] = output for neighborhood pattern i
        rule_bits = [(rule_number >> i) & 1 for i in range(8)]
        self.rule_table = torch.tensor(rule_bits, dtype=torch.float32)

    def to(self, device: torch.device) -> "CellularAutomatonScratch":
        """Move rule table to device."""
        self.rule_table = self.rule_table.to(device)
        return self

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """
        Advance CA by one step using explicit indexing.

        Args:
            state: (B, W) binary tensor.
        Returns:
            (B, W) next state.
        """
        B, W = state.shape
        # Circular padding: wrap last cell to front, first cell to back
        padded = torch.cat([state[:, -1:], state, state[:, :1]], dim=1)

        # Extract neighborhoods
        left = padded[:, :-2]    # (B, W)
        center = padded[:, 1:-1]  # (B, W)
        right = padded[:, 2:]    # (B, W)

        # Compute 3-bit index: left*4 + center*2 + right*1
        indices = (left * 4 + center * 2 + right).long()

        # Lookup rule table
        next_state = self.rule_table[indices]
        return next_state

    def run(self, steps: int, initial_state: torch.Tensor | None = None) -> torch.Tensor:
        """
        Run CA for multiple steps.

        Args:
            steps: Number of time steps.
            initial_state: (B, W) initial state. Defaults to single center cell.
        Returns:
            (B, steps+1, W) history.
        """
        if initial_state is None:
            initial_state = torch.zeros(1, self.width)
            initial_state[0, self.width // 2] = 1.0

        state = initial_state.to(self.rule_table.device)
        history = [state]

        for _ in range(steps):
            state = self.step(state)
            history.append(state)

        return torch.stack(history, dim=1)


# ============================================================================
# Section 2: Entropy Computation from Scratch
# ============================================================================

class EntropyComputerScratch:
    """
    Shannon entropy computed from scratch using log operations.

    For binary vectors: H = -p*log2(p) - (1-p)*log2(1-p)
    where p = mean(state).

    Also supports full distribution entropy for non-binary states
    by computing the histogram-based probability distribution.
    """

    @staticmethod
    def binary_entropy(history: torch.Tensor) -> torch.Tensor:
        """
        Compute binary entropy for each row.

        Args:
            history: (B, T, W) binary history.
        Returns:
            (B, T) entropy values.
        """
        p = history.mean(dim=-1)
        # Clamp to avoid log(0)
        p = p.clamp(min=1e-10, max=1.0 - 1e-10)
        entropy = -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))
        return entropy

    @staticmethod
    def row_entropy(row: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy of a single row treating each unique value as a symbol.

        Args:
            row: (W,) tensor.
        Returns:
            Scalar entropy value.
        """
        unique_vals, counts = torch.unique(row, return_counts=True)
        probs = counts.float() / counts.sum().float()
        probs = probs.clamp(min=1e-10)
        entropy = -(probs * torch.log2(probs)).sum()
        return entropy


# ============================================================================
# Section 3: 2D Diffusion from Scratch
# ============================================================================

class DiffusionScratch:
    """
    2D diffusion via explicit finite differences (no Conv2d).

    The discrete Laplacian at point (i,j):
        nabla^2 u = u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j]

    Update rule:
        u(t+1) = u(t) + alpha * nabla^2 u(t)

    Stability condition: alpha <= 0.25 for 2D.

    Args:
        alpha: Diffusion coefficient.
        grid_size: Spatial grid dimension.
    """

    def __init__(self, alpha: float = 0.2, grid_size: int = 50):
        self.alpha = alpha
        self.grid_size = grid_size

    def laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """
        Compute discrete Laplacian using explicit indexing.

        Args:
            u: (B, H, W) temperature field.
        Returns:
            (B, H, W) Laplacian (zero-padded at boundaries).
        """
        B, H, W = u.shape
        lap = torch.zeros_like(u)

        # Interior points: sum of 4 neighbors minus 4 * center
        lap[:, 1:-1, 1:-1] = (
            u[:, 2:, 1:-1] +    # down
            u[:, :-2, 1:-1] +   # up
            u[:, 1:-1, 2:] +    # right
            u[:, 1:-1, :-2] -   # left
            4 * u[:, 1:-1, 1:-1]  # center
        )
        return lap

    def step(self, u: torch.Tensor) -> torch.Tensor:
        """
        One diffusion step.

        Args:
            u: (B, H, W) current state.
        Returns:
            (B, H, W) next state.
        """
        return u + self.alpha * self.laplacian(u)

    def run(self, steps: int, initial: torch.Tensor | None = None) -> torch.Tensor:
        """
        Simulate diffusion.

        Args:
            steps: Number of time steps.
            initial: (B, H, W) initial condition.
        Returns:
            (B, steps+1, H, W) history.
        """
        if initial is None:
            initial = torch.zeros(1, self.grid_size, self.grid_size)
            cx, cy = self.grid_size // 2, self.grid_size // 2
            initial[0, cx-2:cx+2, cy-2:cy+2] = 1.0

        u = initial
        history = [u]

        for _ in range(steps):
            u = self.step(u)
            history.append(u)

        return torch.stack(history, dim=1)


# ============================================================================
# Section 4: Complexity Measure (Compression-based)
# ============================================================================

class ComplexityMeasure:
    """
    Approximate Kolmogorov complexity via compression ratio.

    True Kolmogorov complexity is uncomputable, but we can approximate it:
        K(x) ~ len(compress(x)) / len(x)

    High ratio = incompressible = complex (random-looking).
    Low ratio = compressible = simple (patterned).

    Rule 30 produces nearly incompressible output despite trivial rules.
    """

    @staticmethod
    def compression_ratio(data: torch.Tensor) -> float:
        """
        Compute compression ratio of a binary tensor.

        Args:
            data: Binary tensor to measure.
        Returns:
            Ratio: compressed_size / original_size (higher = more complex).
        """
        # Convert to bytes
        binary_str = "".join(str(int(x)) for x in data.flatten().tolist())
        raw_bytes = binary_str.encode("ascii")
        compressed = zlib.compress(raw_bytes, level=9)
        return len(compressed) / len(raw_bytes)

    @staticmethod
    def complexity_over_time(history: torch.Tensor) -> list[float]:
        """
        Measure complexity at each time step.

        Args:
            history: (B, T, W) CA history.
        Returns:
            List of compression ratios for each time step.
        """
        T = history.shape[1]
        ratios = []
        for t in range(T):
            row = history[0, t]
            ratio = ComplexityMeasure.compression_ratio(row)
            ratios.append(ratio)
        return ratios


# ============================================================================
# Section 5: Verification
# ============================================================================

def verify_equivalence():
    """
    Comprehensive verification:
    1. Tests CA produces correct Rule 30 patterns.
    2. Tests entropy increases over time for diffusion.
    3. Tests both versions (high-level and scratch) produce same CA state.
    4. Overfit test: neural net learns the CA update rule.
    """
    print("=" * 60)
    print("Verification: Cellular Automaton & Complexity (From Scratch)")
    print("=" * 60)

    set_seed(42)
    device = get_device()

    # ------------------------------------------------------------------
    # Test 1: Rule 30 produces known outputs
    # ------------------------------------------------------------------
    print("\n[Test 1] Rule 30 known output verification")

    ca = CellularAutomatonScratch(rule_number=30, width=11)
    ca.to(device)

    # Start with single center cell: 00000100000
    initial = torch.zeros(1, 11)
    initial[0, 5] = 1.0
    history = ca.run(steps=3, initial_state=initial)

    # Known Rule 30 evolution from center seed (width=11):
    # t=0: 00000100000
    # t=1: 00001110000
    # t=2: 00011001000
    # t=3: 00110111100
    expected_t1 = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32)
    expected_t2 = torch.tensor([[0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0]], dtype=torch.float32)
    expected_t3 = torch.tensor([[0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0]], dtype=torch.float32)

    assert torch.allclose(history[0, 1].cpu(), expected_t1[0]), \
        f"t=1 mismatch: {history[0, 1].cpu().tolist()}"
    assert torch.allclose(history[0, 2].cpu(), expected_t2[0]), \
        f"t=2 mismatch: {history[0, 2].cpu().tolist()}"
    assert torch.allclose(history[0, 3].cpu(), expected_t3[0]), \
        f"t=3 mismatch: {history[0, 3].cpu().tolist()}"
    print("[PASS] Rule 30 produces correct patterns for t=1,2,3")

    # ------------------------------------------------------------------
    # Test 2: Entropy increases over time for diffusion
    # ------------------------------------------------------------------
    print("\n[Test 2] Diffusion entropy increases over time")

    diffusion = DiffusionScratch(alpha=0.2, grid_size=30)
    diff_history = diffusion.run(steps=50)

    # For diffusion: variance decreases as heat spreads (entropy of spatial
    # distribution increases — the field becomes more uniform)
    initial_var = diff_history[:, 0].var().item()
    final_var = diff_history[:, -1].var().item()
    assert final_var < initial_var, \
        f"Diffusion should reduce variance: {initial_var:.6f} -> {final_var:.6f}"
    print(f"[PASS] Variance decreased: {initial_var:.6f} -> {final_var:.6f}")

    # Also verify total energy is conserved (sum stays roughly constant)
    initial_sum = diff_history[:, 0].sum().item()
    final_sum = diff_history[:, -1].sum().item()
    # Allow small boundary loss
    assert abs(initial_sum - final_sum) / abs(initial_sum + 1e-10) < 0.1, \
        f"Energy not conserved: {initial_sum:.4f} -> {final_sum:.4f}"
    print(f"[PASS] Energy approximately conserved: {initial_sum:.4f} -> {final_sum:.4f}")

    # ------------------------------------------------------------------
    # Test 3: Both versions produce same CA state
    # ------------------------------------------------------------------
    print("\n[Test 3] High-level vs scratch produce same output")

    # Import high-level version
    from papers.paper_01_complexity_dynamics.version_a_highlevel import CellularAutomaton1D

    ca_highlevel = CellularAutomaton1D(rule_number=30, width=51)
    ca_scratch = CellularAutomatonScratch(rule_number=30, width=51)

    initial = torch.zeros(1, 51)
    initial[0, 25] = 1.0

    history_hl = ca_highlevel.run(steps=20, initial_state=initial)
    history_sc = ca_scratch.run(steps=20, initial_state=initial)

    assert torch.allclose(history_hl.cpu(), history_sc.cpu()), \
        "High-level and scratch CA produce different results!"
    print("[PASS] Both versions produce identical CA evolution")

    # ------------------------------------------------------------------
    # Test 4: Neural net learns the CA update rule (overfit test)
    # ------------------------------------------------------------------
    print("\n[Test 4] Neural net learns CA update rule (overfit)")

    # Generate training data: input = 3-cell neighborhoods, output = next state
    ca_data = CellularAutomatonScratch(rule_number=30, width=101)
    data_initial = torch.zeros(1, 101)
    data_initial[0, 50] = 1.0
    data_history = ca_data.run(steps=30, initial_state=data_initial)

    # Extract (neighborhood -> output) pairs from history
    inputs = []
    targets = []
    for t in range(30):
        row = data_history[0, t]
        next_row = data_history[0, t + 1]
        padded = torch.cat([row[-1:], row, row[:1]])
        for i in range(101):
            neighborhood = padded[i:i+3]  # [left, center, right]
            inputs.append(neighborhood)
            targets.append(next_row[i:i+1])

    X = torch.stack(inputs)  # (N, 3)
    Y = torch.stack(targets).squeeze(-1)  # (N,)

    # Simple 2-layer net
    net = nn.Sequential(
        nn.Linear(3, 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Sigmoid(),
    )

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    initial_loss = None

    for epoch in range(200):
        pred = net(X).squeeze(-1)
        loss = F.binary_cross_entropy(pred, Y)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    # Check accuracy
    with torch.no_grad():
        pred_binary = (net(X).squeeze(-1) > 0.5).float()
        accuracy = (pred_binary == Y).float().mean().item()

    assert final_loss < initial_loss * 0.3, \
        f"Loss did not decrease enough: {initial_loss:.4f} -> {final_loss:.4f}"
    assert accuracy > 0.95, f"Accuracy too low: {accuracy:.4f}"
    print(f"[PASS] Overfit: loss {initial_loss:.4f} -> {final_loss:.4f}, "
          f"accuracy: {accuracy:.4f}")

    # ------------------------------------------------------------------
    # Bonus: Complexity measurement
    # ------------------------------------------------------------------
    print("\n[Bonus] Compression-based complexity")
    ca_big = CellularAutomatonScratch(rule_number=30, width=201)
    big_initial = torch.zeros(1, 201)
    big_initial[0, 100] = 1.0
    big_history = ca_big.run(steps=100, initial_state=big_initial)

    ratios = ComplexityMeasure.complexity_over_time(big_history)
    print(f"  Complexity at t=1:   {ratios[1]:.4f}")
    print(f"  Complexity at t=50:  {ratios[50]:.4f}")
    print(f"  Complexity at t=100: {ratios[100]:.4f}")
    print(f"  Complexity increases: {ratios[50] > ratios[1]}")

    print("\n" + "=" * 60)
    print("All complexity/dynamics tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
