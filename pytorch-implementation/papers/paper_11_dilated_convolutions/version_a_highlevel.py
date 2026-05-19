"""
Paper 11: Multi-Scale Context Aggregation by Dilated Convolutions
Version A: High-Level PyTorch Implementation

Uses nn.Conv2d with dilation parameter to achieve exponentially growing
receptive fields WITHOUT pooling or striding (no resolution loss).

Key insight: dilation rate d means the kernel has (d-1) holes between elements,
so a 3x3 kernel with dilation=2 covers a 5x5 area, dilation=4 covers 9x9, etc.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Dilated Convolution Module
# ============================================================================

class DilatedConvBlock(nn.Module):
    """
    Single dilated convolution block with batch norm and ReLU.

    A dilated conv with rate d and kernel k has receptive field:
        RF = k + (k-1) * (d-1) = d * (k-1) + 1

    For 3x3 kernel: d=1 -> RF=3, d=2 -> RF=5, d=4 -> RF=9, d=8 -> RF=17

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        dilation: Dilation rate.
        kernel_size: Convolution kernel size.
    """

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1,
                 kernel_size: int = 3):
        super().__init__()
        # padding = dilation * (kernel_size - 1) // 2 maintains spatial size
        padding = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.conv(x)))


# ============================================================================
# Section 2: Multi-Scale Dilated Network
# ============================================================================

class DilatedNet(nn.Module):
    """
    Multi-scale feature extraction using exponentially increasing dilations.

    Stacks dilated convolutions with rates [1, 2, 4, 8, 16] to achieve
    a large receptive field while maintaining full spatial resolution.
    No pooling layers needed.

    Total receptive field for 3x3 kernels with rates [1,2,4,8,16]:
        Grows to cover 67x67 pixels with only 5 layers!
        (vs. 11x11 for 5 standard 3x3 convs)

    Args:
        in_channels: Input channels.
        num_classes: Output classes (per-pixel classification).
        base_channels: Base feature channels.
        dilations: List of dilation rates.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10,
                 base_channels: int = 64, dilations: list[int] | None = None):
        super().__init__()
        dilations = dilations or [1, 2, 4, 8, 16]

        layers = []
        ch_in = in_channels
        for d in dilations:
            layers.append(DilatedConvBlock(ch_in, base_channels, dilation=d))
            ch_in = base_channels
        self.dilated_stack = nn.Sequential(*layers)

        # Global pooling + classification (for image-level task)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) input image.
        Returns:
            (B, num_classes) classification logits.
        """
        features = self.dilated_stack(x)  # Full resolution maintained
        pooled = self.avgpool(features).view(x.size(0), -1)
        return self.fc(pooled)


# ============================================================================
# Section 3: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, GenericTask, AccuracyMetric
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)

    model = DilatedNet(in_channels=3, num_classes=10, base_channels=32)
    x = torch.randn(4, 3, 32, 32)
    print(f"Output shape: {model(x).shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Receptive field demonstration
    print("\nReceptive field growth with dilated 3x3 convolutions:")
    rf = 1
    for d in [1, 2, 4, 8, 16]:
        rf += 2 * d  # Each 3x3 dilated conv adds 2*d to RF
        print(f"  Dilation={d:2d} -> Cumulative RF = {rf}x{rf}")
