"""
Paper 15: Identity Mappings in Deep Residual Networks (Pre-activation ResNet)
Version A: High-Level PyTorch Implementation

Implements the improved ResNet v2 where BatchNorm and ReLU come BEFORE
the convolution (pre-activation), creating a cleaner identity path.

Key difference from original ResNet:
    Original: Conv → BN → ReLU → Conv → BN → (+x) → ReLU
    v2:       BN → ReLU → Conv → BN → ReLU → Conv → (+x)

The v2 ordering ensures the shortcut is truly identity (no ReLU blocking it).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Pre-Activation Residual Block
# ============================================================================

class PreActResidualBlock(nn.Module):
    """
    Pre-activation residual block (He et al., 2016).

    Order: BN → ReLU → Conv → BN → ReLU → Conv → Add identity

    The critical improvement: placing BN and ReLU before conv means the
    shortcut path is a pure identity mapping with no nonlinearity.
    This gives cleaner gradient flow and better training of very deep nets.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        stride: Stride for spatial downsampling.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-activation: BN and ReLU applied BEFORE conv
        out = torch.relu(self.bn1(x))
        shortcut = self.shortcut(out) if len(self.shortcut) > 0 or isinstance(self.shortcut, nn.Conv2d) else x

        out = self.conv1(out)
        out = self.conv2(torch.relu(self.bn2(out)))

        return out + (self.shortcut(x) if isinstance(self.shortcut, nn.Conv2d) else x)


# ============================================================================
# Section 2: Pre-Activation ResNet
# ============================================================================

class PreActResNet(nn.Module):
    """
    Pre-activation ResNet for image classification.

    Uses PreActResidualBlock throughout for clean identity paths.

    Args:
        num_classes: Output classes.
        num_blocks: Blocks per layer.
        in_channels: Input image channels.
    """

    def __init__(self, num_classes: int = 10, num_blocks: int = 3, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 3, padding=1, bias=False)
        self.layer1 = self._make_layer(64, 64, num_blocks, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks, stride=2)
        self.bn_final = nn.BatchNorm2d(256)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [PreActResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(PreActResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = torch.relu(self.bn_final(x))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


if __name__ == "__main__":
    from core import set_seed, MyTrainer, GenericTask, AccuracyMetric
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)
    model = PreActResNet(num_classes=10, num_blocks=2)
    x = torch.randn(4, 3, 32, 32)
    print(f"Output shape: {model(x).shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
