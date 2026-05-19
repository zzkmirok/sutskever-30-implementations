"""
Paper 10: Deep Residual Learning for Image Recognition (ResNet)
Version A: High-Level PyTorch Implementation

Uses nn.Conv2d with skip connections. Demonstrates that residual connections
enable training of very deep networks by providing gradient shortcuts.

Architecture: Conv stem -> N x ResidualBlock -> Global AvgPool -> FC
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Residual Block
# ============================================================================

class ResidualBlock(nn.Module):
    """
    Basic residual block: output = F(x) + x

    The skip connection adds the input directly to the output of two
    convolution layers. This allows gradients to flow directly through
    the identity path, enabling training of very deep networks.

    If input/output dimensions differ, a 1x1 conv projects the shortcut.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        stride: Stride for first conv (2 for downsampling).

    Input/Output: (B, channels, H, W)
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut: identity if dimensions match, else 1x1 conv projection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = torch.relu(out + residual)  # Skip connection
        return out


# ============================================================================
# Section 2: ResNet Model
# ============================================================================

class ResNet(nn.Module):
    """
    ResNet for image classification (adapted for 32x32 images).

    Architecture:
        Conv stem (3→64) → Layer1 (64→64) × N → Layer2 (64→128) × N
        → Layer3 (128→256) × N → Global AvgPool → FC

    Args:
        num_classes: Number of output classes.
        num_blocks: Number of residual blocks per layer.
        in_channels: Input image channels.

    Input: (B, in_channels, 32, 32)
    Output: (B, num_classes)
    """

    def __init__(self, num_classes: int = 10, num_blocks: int = 3, in_channels: int = 3):
        super().__init__()

        # Initial convolution stem
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Residual layers with increasing channels
        self.layer1 = self._make_layer(64, 64, num_blocks, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks, stride=2)

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, in_ch: int, out_ch: int, num_blocks: int, stride: int):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)      # (B, 64, 32, 32)
        x = self.layer1(x)    # (B, 64, 32, 32)
        x = self.layer2(x)    # (B, 128, 16, 16)
        x = self.layer3(x)    # (B, 256, 8, 8)
        x = self.avgpool(x)   # (B, 256, 1, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ============================================================================
# Section 3: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, GenericTask, AccuracyMetric
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)

    X_train = torch.randn(500, 3, 32, 32)
    y_train = torch.randint(0, 10, (500,))
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

    model = ResNet(num_classes=10, num_blocks=2)
    task = GenericTask(model=model, loss_fn=nn.CrossEntropyLoss(),
                       metrics=[AccuracyMetric()], optimizer_params={"lr": 1e-3})
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = MyTrainer(max_epochs=5)
    trainer.fit(task, train_loader)
