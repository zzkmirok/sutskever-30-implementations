"""
Paper 07: ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)
Version A: High-Level PyTorch Implementation

Uses nn.Conv2d, nn.MaxPool2d, nn.Dropout for a simplified AlexNet.
Designed for 32x32 images (CIFAR-like) rather than 224x224 ImageNet.

Architecture: Conv(3→32)→Pool→Conv(32→64)→Pool→Conv(64→128)→Pool→FC→FC→Output
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: AlexNet-style CNN (adapted for 32x32 input)
# ============================================================================

class AlexNetSmall(nn.Module):
    """
    Simplified AlexNet for small images (32x32).

    Key innovations from the original paper:
        - ReLU activation (faster than sigmoid/tanh)
        - Dropout for regularization
        - Max pooling for spatial downsampling
        - Multiple conv layers for hierarchical feature extraction

    Args:
        num_classes: Number of output classes.
        in_channels: Input image channels (3 for RGB, 1 for grayscale).
        dropout: Dropout rate in FC layers.

    Input: (B, in_channels, 32, 32)
    Output: (B, num_classes)
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3, dropout: float = 0.5):
        super().__init__()

        # Feature extraction layers (convolutions)
        self.features = nn.Sequential(
            # Conv1: 3→32 filters, 3x3, padding=1 → output 32x32x32
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # → 16x16x32

            # Conv2: 32→64 filters
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # → 8x8x64

            # Conv3: 64→128 filters
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # → 4x4x128
        )

        # Classification layers (fully connected)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, 32, 32) input images.
        Returns:
            (B, num_classes) class logits.
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x


# ============================================================================
# Section 2: Data Augmentation Module
# ============================================================================

class DataAugmentation(nn.Module):
    """
    Simple data augmentation applied during training.

    Applies random horizontal flip and small random crops.
    Uses nn.Module so it can be part of the model or applied separately.
    """

    def __init__(self, padding: int = 4):
        super().__init__()
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply augmentation during training only."""
        if not self.training:
            return x

        B, C, H, W = x.shape

        # Random horizontal flip
        if torch.rand(1).item() > 0.5:
            x = x.flip(dims=[3])

        # Random crop with padding
        padded = nn.functional.pad(x, [self.padding] * 4, mode="reflect")
        _, _, pH, pW = padded.shape
        top = torch.randint(0, pH - H + 1, (1,)).item()
        left = torch.randint(0, pW - W + 1, (1,)).item()
        x = padded[:, :, top:top + H, left:left + W]

        return x


# ============================================================================
# Section 3: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed, MyTrainer, GenericTask, AccuracyMetric
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(42)

    # Synthetic 32x32 image classification (10 classes)
    NUM_TRAIN = 1000
    NUM_VAL = 200

    X_train = torch.randn(NUM_TRAIN, 3, 32, 32)
    y_train = torch.randint(0, 10, (NUM_TRAIN,))
    X_val = torch.randn(NUM_VAL, 3, 32, 32)
    y_val = torch.randint(0, 10, (NUM_VAL,))

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=32)

    model = AlexNetSmall(num_classes=10)
    task = GenericTask(model=model, loss_fn=nn.CrossEntropyLoss(),
                       metrics=[AccuracyMetric()], optimizer_params={"lr": 1e-3})
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = MyTrainer(max_epochs=10)
    trainer.fit(task, train_loader, val_loader)
