"""
Paper 15: Identity Mappings in Deep Residual Networks
Version B: From-Scratch Implementation

Compares original ResNet block vs pre-activation block to demonstrate
the benefit of clean identity paths for gradient flow.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Original Post-Activation Block (for comparison)
# ============================================================================

class PostActBlock(nn.Module):
    """
    Original ResNet block (post-activation): Conv→BN→ReLU→Conv→BN→(+x)→ReLU

    Problem: The final ReLU after addition modifies the shortcut signal.
    For very deep networks, this accumulated distortion hurts training.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)  # ReLU AFTER addition — blocks identity path


# ============================================================================
# Section 2: Pre-Activation Block (improved)
# ============================================================================

class PreActBlock(nn.Module):
    """
    Pre-activation ResNet block: BN→ReLU→Conv→BN→ReLU→Conv→(+x)

    The shortcut is truly identity — no BN or ReLU modifying it.
    This means: for any layer l and deeper layer L,
        x_L = x_l + sum(F_i(x_i)) for i in [l, L-1]

    Gradient:
        dL/dx_l = dL/dx_L * (1 + dF/dx_l)
    The constant 1 ensures gradients never vanish through the shortcut.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return out + x  # Clean identity — no ReLU on shortcut


# ============================================================================
# Section 3: Comparison Model
# ============================================================================

class PreActResNetScratch(nn.Module):
    """Full pre-activation ResNet for 32x32 images."""

    def __init__(self, num_classes: int = 10, depth: int = 20, in_channels: int = 3):
        super().__init__()
        n_blocks = (depth - 2) // 6  # Standard formula for ResNet depth

        self.conv1 = nn.Conv2d(in_channels, 64, 3, padding=1, bias=False)

        self.blocks = nn.Sequential(*[PreActBlock(64) for _ in range(n_blocks * 3)])

        self.bn_final = nn.BatchNorm2d(64)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.blocks(x)
        x = F.relu(self.bn_final(x))
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(x)


# ============================================================================
# Section 4: Verification — Gradient Flow Comparison
# ============================================================================

def verify_equivalence():
    print("=" * 60)
    print("Verification: Pre-Activation vs Post-Activation ResNet")
    print("=" * 60)

    # Build deep networks of both types
    depth = 20
    post_net = nn.Sequential(*[PostActBlock(64) for _ in range(depth)])
    pre_net = nn.Sequential(*[PreActBlock(64) for _ in range(depth)])

    # Measure gradient magnitude at the input
    x1 = torch.randn(1, 64, 8, 8, requires_grad=True)
    out1 = post_net(x1)
    out1.sum().backward()
    grad_post = x1.grad.abs().mean().item()

    x2 = torch.randn(1, 64, 8, 8, requires_grad=True)
    out2 = pre_net(x2)
    out2.sum().backward()
    grad_pre = x2.grad.abs().mean().item()

    print(f"[INFO] Gradient at input (depth={depth}):")
    print(f"       Post-activation: {grad_post:.6f}")
    print(f"       Pre-activation:  {grad_pre:.6f}")

    # Full model shape test
    model = PreActResNetScratch(num_classes=10, depth=20)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    assert out.shape == (2, 10)
    print(f"[PASS] PreActResNetScratch output shape: {out.shape}")

    # Overfit test
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    y = torch.tensor([0, 1])
    initial_loss = None
    for _ in range(50):
        out = model(x)
        loss = F.cross_entropy(out, y)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.5
    print(f"[PASS] Overfit: {initial_loss:.4f} -> {loss.item():.4f}")
    print("=" * 60)
    print("All identity mapping tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
