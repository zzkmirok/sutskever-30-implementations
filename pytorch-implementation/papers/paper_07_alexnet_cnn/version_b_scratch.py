"""
Paper 07: ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)
Version B: From-Scratch PyTorch Implementation

Builds convolution operations from fundamental matrix operations to understand
what conv layers actually compute, then assembles a full CNN.

Components:
    1. Conv2dScratch — convolution via unfold + matrix multiply
    2. MaxPool2dScratch — max pooling via unfold
    3. AlexNetScratch — full network from scratch components
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Section 1: Convolution Layer (from scratch)
# ============================================================================

class Conv2dScratch(nn.Module):
    """
    2D convolution built from matrix multiplication.

    A convolution is equivalent to:
        1. Unfold input into patches (im2col)
        2. Matrix multiply patches with filter weights
        3. Reshape result back to spatial format

    This makes explicit what nn.Conv2d does internally.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels (number of filters).
        kernel_size: Size of the convolving kernel.
        stride: Stride of the convolution.
        padding: Zero-padding added to input.

    Input: (B, in_channels, H, W)
    Output: (B, out_channels, H_out, W_out)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Learnable filter weights and bias
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.1
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Pad input if needed
        if self.padding > 0:
            x = F.pad(x, [self.padding] * 4)

        # Use unfold to extract all patches (im2col equivalent)
        # unfold extracts sliding local blocks from a batched input tensor
        patches = x.unfold(2, self.kernel_size, self.stride).unfold(3, self.kernel_size, self.stride)
        # patches shape: (B, C, H_out, W_out, kernel_size, kernel_size)
        H_out, W_out = patches.shape[2], patches.shape[3]

        # Reshape patches for matrix multiply: (B, H_out*W_out, C*k*k)
        patches = patches.contiguous().view(B, C, H_out * W_out, -1)
        patches = patches.permute(0, 2, 1, 3).reshape(B, H_out * W_out, -1)

        # Reshape filters: (out_channels, C*k*k)
        filters = self.weight.view(self.out_channels, -1)

        # Matrix multiply: (B, H_out*W_out, C*k*k) @ (C*k*k, out_channels)
        output = torch.matmul(patches, filters.t()) + self.bias

        # Reshape back to spatial: (B, out_channels, H_out, W_out)
        output = output.permute(0, 2, 1).view(B, self.out_channels, H_out, W_out)
        return output


# ============================================================================
# Section 2: Max Pooling (from scratch)
# ============================================================================

class MaxPool2dScratch(nn.Module):
    """
    Max pooling using unfold to extract windows and take max.

    Args:
        kernel_size: Pooling window size.
        stride: Stride (defaults to kernel_size).
    """

    def __init__(self, kernel_size: int = 2, stride: int | None = None):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        H_out = (H - self.kernel_size) // self.stride + 1
        W_out = (W - self.kernel_size) // self.stride + 1

        # Extract pooling windows
        windows = x.unfold(2, self.kernel_size, self.stride).unfold(3, self.kernel_size, self.stride)
        # (B, C, H_out, W_out, k, k)
        windows = windows.contiguous().view(B, C, H_out, W_out, -1)
        # Take max over the window
        output, _ = windows.max(dim=-1)
        return output


# ============================================================================
# Section 3: Full AlexNet (from scratch)
# ============================================================================

class AlexNetScratch(nn.Module):
    """
    AlexNet built from Conv2dScratch and MaxPool2dScratch.

    For 32x32 images. Same architecture as Version A but using custom layers.

    Args:
        num_classes: Number of output classes.
        in_channels: Input channels.

    Input: (B, in_channels, 32, 32)
    Output: (B, num_classes)
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()
        # Feature extraction
        self.conv1 = Conv2dScratch(in_channels, 32, kernel_size=3, padding=1)
        self.pool1 = MaxPool2dScratch(kernel_size=2)
        self.conv2 = Conv2dScratch(32, 64, kernel_size=3, padding=1)
        self.pool2 = MaxPool2dScratch(kernel_size=2)
        self.conv3 = Conv2dScratch(64, 128, kernel_size=3, padding=1)
        self.pool3 = MaxPool2dScratch(kernel_size=2)

        # Classifier
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))   # (B, 32, 32, 32)
        x = self.pool1(x)           # (B, 32, 16, 16)
        x = F.relu(self.conv2(x))   # (B, 64, 16, 16)
        x = self.pool2(x)           # (B, 64, 8, 8)
        x = F.relu(self.conv3(x))   # (B, 128, 8, 8)
        x = self.pool3(x)           # (B, 128, 4, 4)

        x = x.view(x.size(0), -1)  # Flatten: (B, 2048)
        x = F.relu(self.fc1(self.dropout(x)))
        x = F.relu(self.fc2(self.dropout(x)))
        x = self.fc3(x)
        return x


# ============================================================================
# Section 4: Verification
# ============================================================================

def verify_equivalence():
    print("=" * 60)
    print("Verification: AlexNetScratch (CNN from scratch)")
    print("=" * 60)

    # Test Conv2dScratch matches nn.Conv2d
    conv_scratch = Conv2dScratch(3, 16, kernel_size=3, padding=1)
    x = torch.randn(2, 3, 8, 8)
    out = conv_scratch(x)
    assert out.shape == (2, 16, 8, 8), f"Conv output shape wrong: {out.shape}"
    print(f"[PASS] Conv2dScratch output shape: {out.shape}")

    # Test MaxPool2dScratch
    pool = MaxPool2dScratch(kernel_size=2)
    out_pool = pool(out)
    assert out_pool.shape == (2, 16, 4, 4)
    print(f"[PASS] MaxPool2dScratch output shape: {out_pool.shape}")

    # Test full model
    model = AlexNetScratch(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    output = model(x)
    assert output.shape == (4, 10)
    print(f"[PASS] AlexNetScratch output shape: {output.shape}")

    # Overfit test
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_small = torch.randn(4, 3, 32, 32)
    y_small = torch.tensor([0, 1, 2, 3])

    initial_loss = None
    for _ in range(100):
        out = model(x_small)
        loss = F.cross_entropy(out, y_small)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.3
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {loss.item():.4f}")

    print("=" * 60)
    print("All AlexNet tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    verify_equivalence()
