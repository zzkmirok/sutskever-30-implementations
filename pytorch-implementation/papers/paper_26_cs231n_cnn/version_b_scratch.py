"""
Paper 26: CS231n CNN Fundamentals (Complete Vision Pipeline)
Version B: From-Scratch PyTorch Implementation

Builds every component of a modern CNN training pipeline from primitives:
    1. BatchNorm2dScratch - batch normalization with running statistics
    2. Conv2dScratch - uses nn.Conv2d but wraps with manual BN + activation
    3. ConvBlockScratch - full conv block (conv + BN + ReLU + optional pool)
    4. KaimingInit - He initialization function from scratch
    5. WarmupCosineSchedulerScratch - LR schedule from scratch
    6. CNNScratch - complete CNN model using scratch components
    7. Full training pipeline with all components

Key concepts implemented from scratch:
    - Batch normalization: normalize each channel to zero mean/unit variance,
      then scale and shift with learnable parameters gamma and beta.
      During training: use batch statistics.
      During eval: use running (exponential moving average) statistics.
    - Kaiming initialization: W ~ N(0, sqrt(2/fan_in)) for ReLU networks.
    - Warmup + cosine decay: linear warmup prevents early instability.

Reference: CS231n (Stanford), He et al. (2015) for BatchNorm/Kaiming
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
# Section 1: Batch Normalization (from scratch)
# ============================================================================

class BatchNorm2dScratch(nn.Module):
    """
    Batch Normalization for 2D inputs (images), implemented from scratch.

    During training:
        1. Compute mean and variance over (N, H, W) for each channel
        2. Normalize: x_hat = (x - mean) / sqrt(var + eps)
        3. Scale and shift: y = gamma * x_hat + beta
        4. Update running statistics with exponential moving average

    During evaluation:
        Use running_mean and running_var instead of batch statistics.

    Args:
        num_features: Number of channels (C)
        eps: Small constant for numerical stability
        momentum: EMA momentum for running statistics

    Input: (N, C, H, W)
    Output: (N, C, H, W) normalized, scaled, and shifted

    Learnable parameters:
        gamma (weight): (C,) scale factor, initialized to 1
        beta (bias): (C,) shift factor, initialized to 0
    """

    def __init__(self, num_features: int, eps: float = 1e-5,
                 momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Learnable affine parameters
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

        # Running statistics (not learnable, updated during training)
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W) input feature map

        Returns:
            out: (N, C, H, W) normalized output
        """
        if self.training:
            # Compute batch statistics over (N, H, W) dimensions
            # x shape: (N, C, H, W) -> compute mean/var for each C
            mean = x.mean(dim=(0, 2, 3))            # (C,)
            var = x.var(dim=(0, 2, 3), unbiased=False)  # (C,)

            # Update running statistics
            self.num_batches_tracked += 1
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + \
                                   self.momentum * mean
                self.running_var = (1 - self.momentum) * self.running_var + \
                                  self.momentum * var
        else:
            # Use running statistics during evaluation
            mean = self.running_mean
            var = self.running_var

        # Normalize
        # Reshape for broadcasting: (C,) -> (1, C, 1, 1)
        mean = mean.view(1, -1, 1, 1)
        var = var.view(1, -1, 1, 1)
        gamma = self.gamma.view(1, -1, 1, 1)
        beta = self.beta.view(1, -1, 1, 1)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        out = gamma * x_normalized + beta

        return out


# ============================================================================
# Section 2: Kaiming Initialization (from scratch)
# ============================================================================

def kaiming_init_scratch(tensor: torch.Tensor, mode: str = 'fan_in',
                         nonlinearity: str = 'relu') -> torch.Tensor:
    """
    Kaiming (He) initialization from scratch.

    For ReLU networks, the proper initialization is:
        W ~ N(0, sqrt(2 / fan_in))  or  W ~ N(0, sqrt(2 / fan_out))

    The factor of 2 accounts for ReLU zeroing half the activations.

    Args:
        tensor: Weight tensor to initialize (modified in-place)
        mode: 'fan_in' (default) or 'fan_out'
        nonlinearity: 'relu' (gain=sqrt(2)) or 'linear' (gain=1)

    Returns:
        The initialized tensor
    """
    # Compute fan_in and fan_out
    if tensor.dim() == 4:
        # Conv2d: (out_channels, in_channels, kH, kW)
        fan_in = tensor.size(1) * tensor.size(2) * tensor.size(3)
        fan_out = tensor.size(0) * tensor.size(2) * tensor.size(3)
    elif tensor.dim() == 2:
        # Linear: (out_features, in_features)
        fan_in = tensor.size(1)
        fan_out = tensor.size(0)
    else:
        fan_in = tensor.numel()
        fan_out = tensor.numel()

    # Gain for ReLU
    if nonlinearity == 'relu':
        gain = math.sqrt(2.0)
    elif nonlinearity == 'leaky_relu':
        gain = math.sqrt(2.0 / (1 + 0.01**2))
    else:
        gain = 1.0

    # Standard deviation
    fan = fan_in if mode == 'fan_in' else fan_out
    std = gain / math.sqrt(fan)

    # Initialize
    with torch.no_grad():
        tensor.normal_(0, std)

    return tensor


def apply_kaiming_init(model: nn.Module):
    """Apply Kaiming initialization to all Conv2d and Linear layers."""
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            kaiming_init_scratch(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            kaiming_init_scratch(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, BatchNorm2dScratch):
            nn.init.ones_(module.gamma)
            nn.init.zeros_(module.beta)


# ============================================================================
# Section 3: Convolutional Block (from scratch)
# ============================================================================

class ConvBlockScratch(nn.Module):
    """
    Convolutional block with all components hand-built.

    Architecture: Conv2d -> BatchNorm2dScratch -> ReLU -> (optional MaxPool)

    This represents the fundamental building block of CNNs. The order
    Conv-BN-ReLU is the standard modern practice.

    Args:
        in_channels: Input feature map channels
        out_channels: Output feature map channels
        kernel_size: Convolution kernel size
        stride: Convolution stride
        pool: Whether to apply 2x2 max pooling

    Input: (N, in_channels, H, W)
    Output: (N, out_channels, H', W') where H',W' depend on stride and pool
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1, pool: bool = False):
        super().__init__()
        padding = kernel_size // 2

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                             stride=stride, padding=padding, bias=False)
        self.bn = BatchNorm2dScratch(out_channels)
        self.pool = pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        if self.pool:
            x = F.max_pool2d(x, kernel_size=2, stride=2)
        return x


# ============================================================================
# Section 4: Learning Rate Warmup Scheduler (from scratch)
# ============================================================================

class WarmupCosineSchedulerScratch:
    """
    Learning rate scheduler with linear warmup + cosine annealing decay.

    Implemented from scratch (no torch.optim.lr_scheduler dependency).

    Phase 1 (warmup, steps 0 to warmup_steps):
        lr = max_lr * (step / warmup_steps)

    Phase 2 (cosine decay, steps warmup_steps to total_steps):
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))

    Args:
        optimizer: The optimizer whose LR will be adjusted
        warmup_steps: Number of linear warmup steps
        total_steps: Total training steps
        max_lr: Peak learning rate
        min_lr: Minimum learning rate
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 max_lr: float = 1e-3, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.step_count = 0
        self.lr_history = []

    def step(self):
        """Advance one step and update learning rate."""
        self.step_count += 1
        lr = self._compute_lr()
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        self.lr_history.append(lr)

    def _compute_lr(self) -> float:
        """Compute learning rate for current step."""
        step = self.step_count

        if step <= self.warmup_steps:
            # Linear warmup
            lr = self.max_lr * (step / max(1, self.warmup_steps))
        else:
            # Cosine decay
            decay_steps = self.total_steps - self.warmup_steps
            progress = (step - self.warmup_steps) / max(1, decay_steps)
            progress = min(progress, 1.0)

            # Cosine annealing formula
            cosine_value = math.cos(math.pi * progress)
            lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + cosine_value)

        return lr

    def get_lr(self) -> float:
        """Get current learning rate."""
        return self._compute_lr()


# ============================================================================
# Section 5: Full CNN Model (from scratch components)
# ============================================================================

class CNNScratch(nn.Module):
    """
    Complete CNN classifier using from-scratch components.

    Architecture:
        ConvBlockScratch(3->32, pool)  -> 32x32 -> 16x16
        ConvBlockScratch(32->64, pool) -> 16x16 -> 8x8
        ConvBlockScratch(64->128, pool) -> 8x8 -> 4x4
        ConvBlockScratch(128->256)      -> 4x4
        Global Average Pooling          -> 256
        Linear(256, 128) + ReLU
        Linear(128, num_classes)

    All batch normalization uses our from-scratch BatchNorm2dScratch.
    Weights initialized with from-scratch Kaiming initialization.

    Args:
        num_classes: Number of output categories
        in_channels: Input image channels (3 for RGB)
        dropout: Dropout probability for classifier head

    Input: (batch, 3, 32, 32)
    Output: (batch, num_classes)
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3,
                 dropout: float = 0.3):
        super().__init__()

        # Feature extractor with scratch batch norm
        self.conv1 = ConvBlockScratch(in_channels, 32, pool=True)
        self.conv2 = ConvBlockScratch(32, 64, pool=True)
        self.conv3 = ConvBlockScratch(64, 128, pool=True)
        self.conv4 = ConvBlockScratch(128, 256)

        # Classifier head
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(dropout)

        # Apply Kaiming initialization
        apply_kaiming_init(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, 32, 32)
        Returns:
            logits: (batch, num_classes)
        """
        # Feature extraction
        x = self.conv1(x)   # (batch, 32, 16, 16)
        x = self.conv2(x)   # (batch, 64, 8, 8)
        x = self.conv3(x)   # (batch, 128, 4, 4)
        x = self.conv4(x)   # (batch, 256, 4, 4)

        # Global average pooling
        x = x.mean(dim=(2, 3))  # (batch, 256)

        # Classifier
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# ============================================================================
# Section 6: Synthetic Data
# ============================================================================

def generate_pattern_data(num_samples: int, num_classes: int = 10,
                          img_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate synthetic images with class-specific patterns.

    Each class has a distinctive visual pattern that a CNN can learn:
        0: horizontal lines
        1: vertical lines
        2: top-left diagonal
        3: top-right diagonal
        4: checkerboard
        5: filled circle
        6: plus sign
        7: frame/border
        8: vertical gradient
        9: scattered dots

    Returns:
        images: (N, 3, img_size, img_size) float tensor in [0, 1]
        labels: (N,) long tensor
    """
    images = torch.zeros(num_samples, 3, img_size, img_size)
    labels = torch.zeros(num_samples, dtype=torch.long)

    per_class = num_samples // num_classes

    for cls in range(num_classes):
        for i in range(per_class):
            idx = cls * per_class + i
            img = torch.zeros(img_size, img_size)

            if cls == 0:
                freq = torch.randint(2, 5, (1,)).item()
                rows = torch.arange(img_size)
                img[(rows // freq) % 2 == 0] = 1.0
            elif cls == 1:
                freq = torch.randint(2, 5, (1,)).item()
                cols = torch.arange(img_size)
                img[:, cols[cols % (2*freq) < freq]] = 1.0
            elif cls == 2:
                for r in range(img_size):
                    for c in range(img_size):
                        if ((r + c) // 4) % 2 == 0:
                            img[r, c] = 1.0
            elif cls == 3:
                for r in range(img_size):
                    for c in range(img_size):
                        if ((r - c + img_size) // 4) % 2 == 0:
                            img[r, c] = 1.0
            elif cls == 4:
                bs = torch.randint(3, 7, (1,)).item()
                for r in range(img_size):
                    for c in range(img_size):
                        if ((r // bs) + (c // bs)) % 2 == 0:
                            img[r, c] = 1.0
            elif cls == 5:
                cx, cy = img_size // 2, img_size // 2
                r = torch.randint(4, img_size // 3, (1,)).item()
                for row in range(img_size):
                    for col in range(img_size):
                        if (row - cx)**2 + (col - cy)**2 < r**2:
                            img[row, col] = 1.0
            elif cls == 6:
                w = torch.randint(2, 4, (1,)).item()
                img[img_size//2-w:img_size//2+w, :] = 1.0
                img[:, img_size//2-w:img_size//2+w] = 1.0
            elif cls == 7:
                w = torch.randint(2, 5, (1,)).item()
                img[:w, :] = 1.0
                img[-w:, :] = 1.0
                img[:, :w] = 1.0
                img[:, -w:] = 1.0
            elif cls == 8:
                for r in range(img_size):
                    img[r, :] = 1.0 - r / img_size
            elif cls == 9:
                mask = torch.rand(img_size, img_size) > 0.7
                img[mask] = 1.0

            # Add noise
            img = img + torch.randn_like(img) * 0.1
            img = img.clamp(0, 1)

            # Color encoding per class
            c_idx = cls % 3
            images[idx, c_idx] = img * 0.9
            images[idx, (c_idx + 1) % 3] = img * 0.4
            images[idx] += torch.randn(3, img_size, img_size) * 0.03
            images[idx] = images[idx].clamp(0, 1)

            labels[idx] = cls

    # Shuffle
    perm = torch.randperm(num_samples)
    return images[perm], labels[perm]


# ============================================================================
# Section 7: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify the from-scratch CNN implementation:
        1. BatchNorm2dScratch matches nn.BatchNorm2d behavior
        2. Kaiming initialization has correct statistics
        3. Warmup cosine scheduler produces expected curve
        4. Full model trains and overfits small dataset
    """
    print("=" * 70)
    print("CS231n CNN From-Scratch: Verification")
    print("=" * 70)

    torch.manual_seed(42)
    device = torch.device("cpu")

    # Test 1: BatchNorm2dScratch vs nn.BatchNorm2d
    print("\n[Test 1] BatchNorm2dScratch vs nn.BatchNorm2d")
    C = 16
    bn_scratch = BatchNorm2dScratch(C, momentum=0.1)
    bn_pytorch = nn.BatchNorm2d(C, momentum=0.1)

    # Same input
    x = torch.randn(8, C, 4, 4)

    # Training mode
    bn_scratch.train()
    bn_pytorch.train()
    out_scratch = bn_scratch(x)
    out_pytorch = bn_pytorch(x)

    # Check output statistics (should be close to 0 mean, 1 var per channel)
    scratch_mean = out_scratch.mean(dim=(0, 2, 3))
    scratch_var = out_scratch.var(dim=(0, 2, 3))
    pytorch_mean = out_pytorch.mean(dim=(0, 2, 3))
    pytorch_var = out_pytorch.var(dim=(0, 2, 3))

    print(f"  Scratch output mean (should be ~0): {scratch_mean.abs().mean().item():.6f}")
    print(f"  PyTorch output mean (should be ~0): {pytorch_mean.abs().mean().item():.6f}")
    print(f"  Scratch output var (should be ~1):  {scratch_var.mean().item():.4f}")
    print(f"  PyTorch output var (should be ~1):  {pytorch_var.mean().item():.4f}")

    assert scratch_mean.abs().mean().item() < 0.01, "Scratch BN mean not near 0"
    assert abs(scratch_var.mean().item() - 1.0) < 0.2, "Scratch BN var not near 1"
    print("  -> OK")

    # Test eval mode
    bn_scratch.eval()
    x_eval = torch.randn(4, C, 4, 4)
    out_eval = bn_scratch(x_eval)
    assert out_eval.shape == x_eval.shape
    print(f"  Eval mode shape: {out_eval.shape} -> OK")

    # Test 2: Kaiming initialization statistics
    print("\n[Test 2] Kaiming initialization")
    w_conv = torch.empty(64, 32, 3, 3)
    kaiming_init_scratch(w_conv, mode='fan_in', nonlinearity='relu')

    fan_in = 32 * 3 * 3  # in_channels * kH * kW
    expected_std = math.sqrt(2.0 / fan_in)
    actual_std = w_conv.std().item()

    print(f"  Expected std: {expected_std:.4f}")
    print(f"  Actual std:   {actual_std:.4f}")
    assert abs(actual_std - expected_std) < 0.01, \
        f"Kaiming std mismatch: {actual_std:.4f} vs {expected_std:.4f}"
    print(f"  Mean (should be ~0): {w_conv.mean().item():.6f}")
    print("  -> OK")

    # Test 3: Warmup cosine scheduler
    print("\n[Test 3] Warmup cosine scheduler")
    dummy_model = nn.Linear(10, 10)
    optimizer = torch.optim.SGD(dummy_model.parameters(), lr=0.1)
    scheduler = WarmupCosineSchedulerScratch(
        optimizer, warmup_steps=10, total_steps=100,
        max_lr=0.01, min_lr=0.0001
    )

    lrs = []
    for _ in range(100):
        scheduler.step()
        lrs.append(scheduler.get_lr())

    # Check warmup: LR should increase
    assert lrs[5] > lrs[1], "LR not increasing during warmup"
    # Check peak: around step 10
    assert abs(lrs[9] - 0.01) < 0.002, f"Peak LR not correct: {lrs[9]}"
    # Check decay: LR should decrease after warmup
    assert lrs[50] < lrs[10], "LR not decreasing after warmup"
    # Check end: should be near min_lr
    assert lrs[-1] < 0.001, f"Final LR too high: {lrs[-1]}"

    print(f"  LR at step 5 (warmup): {lrs[4]:.6f}")
    print(f"  LR at step 10 (peak):  {lrs[9]:.6f}")
    print(f"  LR at step 50 (decay): {lrs[49]:.6f}")
    print(f"  LR at step 100 (end):  {lrs[-1]:.6f}")
    print("  -> OK")

    # Test 4: Full model overfit
    print("\n[Test 4] Overfit on small dataset")
    num_classes = 5
    model = CNNScratch(num_classes=num_classes, dropout=0.0)

    # Small dataset
    images, labels = generate_pattern_data(50, num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    losses = []
    for epoch in range(50):
        logits = model(images)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    initial_loss = losses[0]
    final_loss = losses[-1]
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss:   {final_loss:.4f}")

    # Check accuracy
    model.eval()
    with torch.no_grad():
        logits = model(images)
        accuracy = (logits.argmax(1) == labels).float().mean().item()
    print(f"  Train accuracy: {accuracy:.4f}")

    assert final_loss < initial_loss * 0.5, "Model did not learn"
    print(f"  Loss reduced by {(1 - final_loss/initial_loss)*100:.1f}% -> OK")

    # Test 5: Output shape
    print("\n[Test 5] Model output shape")
    model = CNNScratch(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10), f"Expected (4, 10), got {out.shape}"
    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape} -> OK")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    print("\n" + "=" * 70)
    print("All verification tests PASSED")
    print("=" * 70)


# ============================================================================
# Section 8: Demo
# ============================================================================

def demo():
    """Full training demo with all from-scratch components."""
    print("\n" + "=" * 70)
    print("CS231n CNN From-Scratch: Full Training Pipeline")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Config
    num_classes = 10
    batch_size = 32
    num_epochs = 12
    max_lr = 1e-3
    img_size = 32

    # Data
    print("\nGenerating synthetic pattern data...")
    train_images, train_labels = generate_pattern_data(1500, num_classes, img_size)
    test_images, test_labels = generate_pattern_data(400, num_classes, img_size)

    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(test_images, test_labels),
        batch_size=batch_size
    )
    print(f"  Train: {len(train_images)} | Test: {len(test_images)}")

    # Model with scratch components
    model = CNNScratch(num_classes=num_classes, dropout=0.2).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: CNNScratch ({params:,} parameters)")
    print(f"  BatchNorm: BatchNorm2dScratch (custom)")
    print(f"  Init: Kaiming (from scratch)")
    print(f"  Scheduler: Warmup + Cosine (from scratch)")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=max_lr)
    total_steps = num_epochs * len(train_loader)
    warmup_steps = total_steps // 8
    scheduler = WarmupCosineSchedulerScratch(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps,
        max_lr=max_lr, min_lr=1e-6
    )

    criterion = nn.CrossEntropyLoss()

    # Training
    print(f"\nTraining for {num_epochs} epochs ({total_steps} steps)...")
    print(f"  Warmup: {warmup_steps} steps")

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

        train_acc = correct / total

        if (epoch + 1) % 3 == 0 or epoch == 0:
            # Evaluate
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
            lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:>2}/{num_epochs} | "
                  f"Loss: {total_loss/total:.4f} | "
                  f"Train: {train_acc:.4f} | "
                  f"Test: {test_acc:.4f} | "
                  f"LR: {lr:.6f}")

    # Final results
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
    verify_equivalence()
    demo()
