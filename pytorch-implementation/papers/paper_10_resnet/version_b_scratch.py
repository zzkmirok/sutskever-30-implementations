"""
Paper 10: Deep Residual Learning for Image Recognition (ResNet)
Version B: From-Scratch PyTorch Implementation

Builds residual blocks explicitly to show:
    1. Why plain deep networks degrade (vanishing gradients)
    2. How skip connections solve this (identity shortcuts)
    3. The exact gradient flow through residual paths
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Plain Block (no skip connection) — for comparison
# ============================================================================

class PlainBlock(nn.Module):
    """
    Plain convolutional block WITHOUT skip connection.

    Demonstrates the degradation problem: deeper plain networks
    can perform WORSE than shallower ones because gradients vanish.

    Architecture: Conv → BN → ReLU → Conv → BN → ReLU
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        return out  # No skip connection!


# ============================================================================
# Section 2: Residual Block (from scratch)
# ============================================================================

class ResidualBlockScratch(nn.Module):
    """
    Residual block: output = F(x) + x

    The key insight: learning F(x) = H(x) - x (the residual) is easier
    than learning H(x) directly. If the optimal mapping is close to identity,
    the network only needs to learn small perturbations.

    Gradient flow:
        dL/dx = dL/dout * (dF/dx + 1)
        The +1 term ensures gradients always have a direct path back.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        stride: Stride (2 for spatial downsampling).
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Identity shortcut or projection shortcut
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # THE SKIP CONNECTION: add identity directly to output
        out = out + identity
        out = F.relu(out)
        return out


# ============================================================================
# Section 3: Full ResNet (from scratch blocks)
# ============================================================================

class ResNetScratch(nn.Module):
    """
    ResNet assembled from ResidualBlockScratch components.

    Args:
        num_classes: Output classes.
        num_blocks: Blocks per layer.
        in_channels: Input image channels.
    """

    def __init__(self, num_classes: int = 10, num_blocks: int = 3, in_channels: int = 3):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.layer1 = self._make_layer(64, 64, num_blocks, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [ResidualBlockScratch(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlockScratch(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ============================================================================
# Section 4: Verification
# ============================================================================

def verify_equivalence():
    print("=" * 60)
    print("Verification: ResNetScratch")
    print("=" * 60)

    model = ResNetScratch(num_classes=10, num_blocks=2)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)
    print(f"[PASS] ResNet output shape: {out.shape}")

    # Overfit test
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    y = torch.tensor([0, 1, 2, 3])
    initial_loss = None
    for _ in range(50):
        out = model(x)
        loss = F.cross_entropy(out, y)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.3
    print(f"[PASS] Overfit: {initial_loss:.4f} -> {loss.item():.4f}")

    # Compare plain vs residual gradient magnitudes
    plain = nn.Sequential(*[PlainBlock(64) for _ in range(10)])
    resid = nn.Sequential(*[ResidualBlockScratch(64, 64) for _ in range(10)])

    x_test = torch.randn(1, 64, 8, 8, requires_grad=True)
    out_plain = plain(x_test)
    out_plain.sum().backward()
    grad_plain = x_test.grad.abs().mean().item()

    x_test2 = torch.randn(1, 64, 8, 8, requires_grad=True)
    out_resid = resid(x_test2)
    out_resid.sum().backward()
    grad_resid = x_test2.abs().mean().item()

    print(f"[INFO] Gradient magnitude — Plain: {grad_plain:.6f}, Residual: {grad_resid:.6f}")
    print("=" * 60)
    print("All ResNet tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
