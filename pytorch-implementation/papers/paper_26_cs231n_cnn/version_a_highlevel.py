"""
Paper 26: CS231n CNN Fundamentals (Complete Vision Pipeline)
Version A: High-Level PyTorch Implementation

Full computer vision pipeline using standard PyTorch modules, covering
the key concepts from Stanford's CS231n course:
    1. CNN Feature Extractor (Conv + BatchNorm + ReLU + MaxPool)
    2. Batch Normalization (nn.BatchNorm2d)
    3. Dropout for regularization
    4. Learning rate scheduling (warmup + cosine decay)
    5. Weight initialization strategies (Xavier, Kaiming)
    6. Data augmentation (synthetic)

This represents the "standard recipe" for training CNNs that emerged
from years of empirical research in computer vision.

Architecture:
    Input (3, 32, 32) -> Conv blocks -> Global AvgPool -> FC -> Classes

Task: Image classification on synthetic patterns (no downloads needed)

Reference: CS231n: Convolutional Neural Networks for Visual Recognition
           (Stanford, Karpathy et al.)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


# ============================================================================
# Section 1: Weight Initialization
# ============================================================================

def xavier_init(module: nn.Module):
    """
    Xavier/Glorot initialization: designed for sigmoid/tanh activations.

    For a layer with fan_in and fan_out:
        W ~ Uniform(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))

    Maintains variance of activations across layers when using linear activations.
    """
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def kaiming_init(module: nn.Module):
    """
    Kaiming/He initialization: designed for ReLU activations.

    For a layer with fan_in:
        W ~ Normal(0, sqrt(2/fan_in))

    Accounts for the fact that ReLU zeros out half the activations,
    so variance needs to be doubled to compensate.
    """
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


# ============================================================================
# Section 2: CNN Feature Extractor
# ============================================================================

class ConvBlock(nn.Module):
    """
    Standard convolutional block: Conv -> BatchNorm -> ReLU -> (optional Pool)

    This is the fundamental building block of modern CNNs.
    BatchNorm normalizes activations to zero mean and unit variance,
    allowing higher learning rates and reducing sensitivity to initialization.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Convolution kernel size
        stride: Convolution stride
        pool: Whether to apply 2x2 max pooling after activation
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1, pool: bool = False):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size,
                     stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNClassifier(nn.Module):
    """
    Complete CNN classifier with modern best practices.

    Architecture:
        ConvBlock(3->32, pool) -> ConvBlock(32->64, pool) ->
        ConvBlock(64->128, pool) -> ConvBlock(128->256) ->
        Global AvgPool -> Dropout -> FC(256->128) -> ReLU ->
        Dropout -> FC(128->num_classes)

    Uses:
        - Batch normalization after each conv layer
        - Kaiming initialization for ReLU compatibility
        - Global average pooling instead of large FC layers
        - Dropout for regularization in the classifier head

    Args:
        num_classes: Number of output classes
        in_channels: Input image channels (default 3 for RGB)
        dropout: Dropout probability

    Input: (batch, 3, 32, 32)
    Output: (batch, num_classes)
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3,
                 dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(in_channels, 32, pool=True),     # 32x32 -> 16x16
            ConvBlock(32, 64, pool=True),              # 16x16 -> 8x8
            ConvBlock(64, 128, pool=True),             # 8x8 -> 4x4
            ConvBlock(128, 256),                       # 4x4 -> 4x4
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                   # 4x4 -> 1x1
            nn.Flatten(),                              # -> 256
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        # Apply Kaiming initialization
        self.apply(kaiming_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, height, width)
        Returns:
            logits: (batch, num_classes)
        """
        features = self.features(x)
        logits = self.classifier(features)
        return logits


# ============================================================================
# Section 3: Learning Rate Scheduling
# ============================================================================

class WarmupCosineScheduler:
    """
    Learning rate scheduler with linear warmup + cosine decay.

    Schedule:
        - Warmup phase (0 to warmup_steps): linearly increase lr from 0 to max_lr
        - Cosine phase (warmup_steps to total_steps): decay lr following cosine curve

    This is the standard schedule used in modern vision models (ViT, etc.)

    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        max_lr: Peak learning rate (reached at end of warmup)
        min_lr: Minimum learning rate at end of cosine decay
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 max_lr: float = 1e-3, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.current_step = 0

    def step(self):
        """Update learning rate for current step."""
        self.current_step += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_lr(self) -> float:
        """Compute current learning rate."""
        if self.current_step <= self.warmup_steps:
            # Linear warmup
            return self.max_lr * (self.current_step / max(1, self.warmup_steps))
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / \
                      max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return self.min_lr + (self.max_lr - self.min_lr) * cosine_decay


# ============================================================================
# Section 4: Synthetic Data Generation
# ============================================================================

def generate_synthetic_image_data(num_samples: int, num_classes: int = 10,
                                   img_size: int = 32,
                                   channels: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate synthetic image classification data.

    Creates images with distinct patterns for each class:
        - Class 0: horizontal stripes
        - Class 1: vertical stripes
        - Class 2: diagonal (top-left to bottom-right)
        - Class 3: diagonal (top-right to bottom-left)
        - Class 4: checkerboard
        - Class 5: circle in center
        - Class 6: cross pattern
        - Class 7: border/frame
        - Class 8: top-heavy gradient
        - Class 9: random dots

    Args:
        num_samples: Total number of images to generate
        num_classes: Number of classes
        img_size: Image height and width
        channels: Number of color channels

    Returns:
        images: (num_samples, channels, img_size, img_size)
        labels: (num_samples,)
    """
    images = torch.zeros(num_samples, channels, img_size, img_size)
    labels = torch.zeros(num_samples, dtype=torch.long)

    samples_per_class = num_samples // num_classes

    for cls in range(num_classes):
        start = cls * samples_per_class
        end = start + samples_per_class

        for i in range(start, end):
            # Generate base pattern
            img = torch.zeros(img_size, img_size)

            if cls == 0:  # Horizontal stripes
                freq = np.random.randint(2, 6)
                for row in range(img_size):
                    if (row // freq) % 2 == 0:
                        img[row, :] = 1.0
            elif cls == 1:  # Vertical stripes
                freq = np.random.randint(2, 6)
                for col in range(img_size):
                    if (col // freq) % 2 == 0:
                        img[:, col] = 1.0
            elif cls == 2:  # Diagonal
                for row in range(img_size):
                    for col in range(img_size):
                        if ((row + col) // 4) % 2 == 0:
                            img[row, col] = 1.0
            elif cls == 3:  # Anti-diagonal
                for row in range(img_size):
                    for col in range(img_size):
                        if ((row - col + img_size) // 4) % 2 == 0:
                            img[row, col] = 1.0
            elif cls == 4:  # Checkerboard
                block = np.random.randint(2, 8)
                for row in range(img_size):
                    for col in range(img_size):
                        if ((row // block) + (col // block)) % 2 == 0:
                            img[row, col] = 1.0
            elif cls == 5:  # Circle
                cx, cy = img_size // 2, img_size // 2
                r = np.random.randint(5, img_size // 3)
                for row in range(img_size):
                    for col in range(img_size):
                        if (row - cx)**2 + (col - cy)**2 < r**2:
                            img[row, col] = 1.0
            elif cls == 6:  # Cross
                w = np.random.randint(2, 5)
                img[img_size//2-w:img_size//2+w, :] = 1.0
                img[:, img_size//2-w:img_size//2+w] = 1.0
            elif cls == 7:  # Border
                w = np.random.randint(2, 6)
                img[:w, :] = 1.0
                img[-w:, :] = 1.0
                img[:, :w] = 1.0
                img[:, -w:] = 1.0
            elif cls == 8:  # Top gradient
                for row in range(img_size):
                    img[row, :] = 1.0 - row / img_size
            elif cls == 9:  # Random dots
                mask = torch.rand(img_size, img_size) > 0.7
                img[mask] = 1.0

            # Add noise
            noise = torch.randn(img_size, img_size) * 0.1
            img = (img + noise).clamp(0, 1)

            # Assign to random channels with class-specific color
            color = torch.zeros(channels)
            color[cls % channels] = 0.8
            color[(cls + 1) % channels] = 0.4

            for c in range(channels):
                images[i, c] = img * color[c] + torch.randn(img_size, img_size) * 0.05

            labels[i] = cls

    # Shuffle
    perm = torch.randperm(num_samples)
    return images[perm], labels[perm]


# ============================================================================
# Section 5: Training Loop
# ============================================================================

def demo():
    """Train CNN on synthetic pattern classification."""
    print("=" * 70)
    print("CS231n CNN Fundamentals - High-Level PyTorch Demo")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Hyperparameters
    num_classes = 10
    batch_size = 64
    num_epochs = 15
    max_lr = 1e-3
    img_size = 32

    # Generate data
    print("\nGenerating synthetic image data...")
    train_images, train_labels = generate_synthetic_image_data(2000, num_classes, img_size)
    test_images, test_labels = generate_synthetic_image_data(500, num_classes, img_size)

    train_dataset = TensorDataset(train_images, train_labels)
    test_dataset = TensorDataset(test_images, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    print(f"  Train: {len(train_dataset)} images")
    print(f"  Test:  {len(test_dataset)} images")
    print(f"  Classes: {num_classes}")
    print(f"  Image size: {img_size}x{img_size}x3")

    # Model
    model = CNNClassifier(num_classes=num_classes, dropout=0.3).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {params:,}")
    print(f"Initialization: Kaiming (He)")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.01)
    total_steps = num_epochs * len(train_loader)
    warmup_steps = total_steps // 10
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps,
        max_lr=max_lr, min_lr=1e-6
    )

    print(f"Schedule: {warmup_steps} warmup steps + cosine decay")
    print(f"Total steps: {total_steps}")

    # Training
    print(f"\nTraining for {num_epochs} epochs...")
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += images.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # Evaluate
        if (epoch + 1) % 3 == 0 or epoch == 0:
            model.eval()
            test_correct = 0
            test_total = 0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    logits = model(images)
                    test_correct += (logits.argmax(1) == labels).sum().item()
                    test_total += images.size(0)
            test_acc = test_correct / test_total

            current_lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:>2}/{num_epochs} | "
                  f"Loss: {train_loss:.4f} | "
                  f"Train acc: {train_acc:.4f} | "
                  f"Test acc: {test_acc:.4f} | "
                  f"LR: {current_lr:.6f}")

    # Final evaluation
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            test_correct += (logits.argmax(1) == labels).sum().item()
            test_total += images.size(0)

    print(f"\nFinal test accuracy: {test_correct/test_total:.4f}")
    print("Done!")


if __name__ == "__main__":
    demo()
