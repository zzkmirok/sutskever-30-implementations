"""
Paper 18: Relational Memory Core (Relational RNN)
Version A: High-Level PyTorch Implementation

Implements the Relational Memory Core from "Relational recurrence" which
augments an LSTM with multi-head self-attention over memory slots.

Key idea: maintain a matrix of memory slots that interact via attention
at each time step, allowing the model to reason about relationships
between stored memories.

Architecture:
    - Memory matrix: (batch, num_slots, slot_dim)
    - At each timestep:
        1. Input is projected and used to gate memory updates
        2. Multi-head self-attention over memory slots (relational reasoning)
        3. LSTM-style gating: input gate, forget gate, output gate
        4. Memory slots are updated via gated attention output
    - Final classification: mean-pool memory slots -> linear classifier

Input: (batch_size, seq_len, input_dim) sequential input
Output: (batch_size, num_classes) classification logits
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================================
# Section 1: Relational Memory Core
# ============================================================================

class RelationalMemoryCore(nn.Module):
    """
    Relational Memory Core: LSTM-style RNN with multi-head self-attention
    over memory slots.

    At each timestep, the model:
        1. Prepends the input as a temporary memory slot
        2. Applies multi-head self-attention over all slots
        3. Uses LSTM-style gates to control memory updates
        4. Updates each memory slot independently

    This allows memories to interact and form relational representations.

    Args:
        input_dim: Dimension of input at each timestep.
        num_slots: Number of memory slots.
        slot_dim: Dimension of each memory slot.
        num_heads: Number of attention heads.
        dropout: Dropout rate.

    State: memory matrix (batch_size, num_slots, slot_dim)
    Input per step: (batch_size, input_dim)
    Output per step: (batch_size, num_slots * slot_dim) flattened memory
    """

    def __init__(self, input_dim: int, num_slots: int = 4,
                 slot_dim: int = 64, num_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_heads = num_heads

        assert slot_dim % num_heads == 0, "slot_dim must be divisible by num_heads"

        # Project input to slot dimension (to prepend as temporary slot)
        self.input_proj = nn.Linear(input_dim, slot_dim)

        # Multi-head self-attention over memory slots
        self.attention = nn.MultiheadAttention(
            embed_dim=slot_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(slot_dim)

        # Feed-forward after attention
        self.ff = nn.Sequential(
            nn.Linear(slot_dim, slot_dim * 4),
            nn.ReLU(),
            nn.Linear(slot_dim * 4, slot_dim),
        )
        self.ff_norm = nn.LayerNorm(slot_dim)

        # LSTM-style gates for memory update
        # Gates are computed from [attended_slot, current_memory_slot]
        gate_input_dim = slot_dim + slot_dim
        self.gate_linear = nn.Linear(gate_input_dim, 3 * slot_dim)

        # Initial memory (learned)
        self.initial_memory = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.01)

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Initialize memory slots for a batch.

        Args:
            batch_size: Number of sequences in the batch.
            device: Target device.

        Returns:
            (batch_size, num_slots, slot_dim) initial memory state.
        """
        return self.initial_memory.expand(batch_size, -1, -1).contiguous()

    def forward_step(self, x: torch.Tensor,
                     memory: torch.Tensor) -> torch.Tensor:
        """
        Process one timestep.

        Args:
            x: (B, input_dim) input at current timestep.
            memory: (B, num_slots, slot_dim) current memory state.

        Returns:
            (B, num_slots, slot_dim) updated memory state.
        """
        batch_size = x.size(0)

        # Project input to slot dimension
        x_proj = self.input_proj(x).unsqueeze(1)  # (B, 1, slot_dim)

        # Prepend input as temporary slot for attention
        # This allows memory slots to attend to the new input
        memory_with_input = torch.cat([x_proj, memory], dim=1)  # (B, num_slots+1, slot_dim)

        # Multi-head self-attention (all slots attend to all slots + input)
        attended, _ = self.attention(
            memory_with_input, memory_with_input, memory_with_input
        )
        attended = self.attn_norm(memory_with_input + attended)

        # Feed-forward with residual
        ff_out = self.ff(attended)
        attended = self.ff_norm(attended + ff_out)

        # Remove the input slot, keep only memory slot outputs
        attended_memory = attended[:, 1:, :]  # (B, num_slots, slot_dim)

        # LSTM-style gating for each memory slot
        # Gate inputs: [attended_slot, current_memory_slot]
        gate_input = torch.cat([attended_memory, memory], dim=-1)  # (B, num_slots, 2*slot_dim)
        gates = self.gate_linear(gate_input)  # (B, num_slots, 3*slot_dim)

        # Split into forget, input, output gates
        f_gate, i_gate, o_gate = gates.chunk(3, dim=-1)
        f_gate = torch.sigmoid(f_gate)
        i_gate = torch.sigmoid(i_gate)
        o_gate = torch.sigmoid(o_gate)

        # Candidate new memory content
        candidate = torch.tanh(attended_memory)

        # Update memory: forget old + input new
        new_memory = f_gate * memory + i_gate * candidate
        # Apply output gate
        new_memory = o_gate * torch.tanh(new_memory)

        return new_memory

    def forward(self, x: torch.Tensor,
                memory: torch.Tensor = None) -> tuple:
        """
        Process full sequence.

        Args:
            x: (B, T, input_dim) input sequence.
            memory: Optional initial memory. If None, uses learned initial memory.

        Returns:
            Tuple of:
                - (B, T, num_slots * slot_dim) output at each timestep
                - (B, num_slots, slot_dim) final memory state
        """
        batch_size, seq_len, _ = x.shape

        if memory is None:
            memory = self.init_memory(batch_size, x.device)

        outputs = []
        for t in range(seq_len):
            memory = self.forward_step(x[:, t, :], memory)
            # Flatten memory slots as output
            outputs.append(memory.reshape(batch_size, -1))

        outputs = torch.stack(outputs, dim=1)  # (B, T, num_slots * slot_dim)
        return outputs, memory


# ============================================================================
# Section 2: Full Relational RNN Model
# ============================================================================

class RelationalRNN(nn.Module):
    """
    Relational RNN for sequence classification.

    Uses RelationalMemoryCore to process sequences, then classifies
    based on the final memory state.

    Args:
        input_dim: Input feature dimension per timestep.
        num_slots: Number of memory slots.
        slot_dim: Dimension per memory slot.
        num_heads: Attention heads for memory interaction.
        num_classes: Number of output classes.
        dropout: Dropout rate.

    Input: (batch_size, seq_len, input_dim)
    Output: (batch_size, num_classes)
    """

    def __init__(self, input_dim: int, num_slots: int = 4,
                 slot_dim: int = 64, num_heads: int = 4,
                 num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.rmc = RelationalMemoryCore(
            input_dim=input_dim,
            num_slots=num_slots,
            slot_dim=slot_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        # Classifier on mean-pooled final memory
        self.classifier = nn.Sequential(
            nn.Linear(slot_dim, slot_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(slot_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: process sequence then classify.

        Args:
            x: (B, T, input_dim) input sequence.

        Returns:
            (B, num_classes) classification logits.
        """
        _, final_memory = self.rmc(x)  # (B, num_slots, slot_dim)
        # Mean pool over memory slots
        pooled = final_memory.mean(dim=1)  # (B, slot_dim)
        return self.classifier(pooled)


# ============================================================================
# Section 3: Synthetic Sequential Reasoning Task
# ============================================================================

def generate_sequential_reasoning_data(num_samples: int = 1000,
                                       seq_len: int = 20,
                                       input_dim: int = 8,
                                       seed: int = 42):
    """
    Generate a sequential reasoning task.

    Task: A sequence of "events" (vectors). At certain positions, a "marker"
    is placed (first dim > threshold). The label depends on the RELATIONSHIP
    between marked positions (e.g., whether the sum of features at marked
    positions is positive or negative).

    This requires the model to:
        1. Remember marked positions across time
        2. Reason about relationships between stored memories

    Args:
        num_samples: Number of sequences.
        seq_len: Length of each sequence.
        input_dim: Feature dimension at each step.
        seed: Random seed.

    Returns:
        (sequences, labels) tensors.
    """
    torch.manual_seed(seed)

    sequences = torch.randn(num_samples, seq_len, input_dim) * 0.5

    labels = torch.zeros(num_samples, dtype=torch.long)

    for i in range(num_samples):
        # Place 2-3 markers at random positions
        num_markers = torch.randint(2, 4, (1,)).item()
        marker_pos = torch.randperm(seq_len)[:num_markers]

        # Set marker signal (first dim is large)
        sequences[i, marker_pos, 0] = 2.0

        # Label depends on sum of features at marked positions
        marker_features = sequences[i, marker_pos, 1:]  # Exclude marker dim
        feature_sum = marker_features.sum().item()

        # Binary classification: positive sum -> class 1, negative -> class 0
        labels[i] = 1 if feature_sum > 0 else 0

    return sequences, labels


# ============================================================================
# Section 4: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    print("=" * 60)
    print("Relational Memory Core (Relational RNN) - High-Level Demo")
    print("=" * 60)

    # Configuration
    input_dim = 8
    seq_len = 20
    num_slots = 4
    slot_dim = 32
    num_heads = 4
    num_classes = 2
    batch_size = 32

    # Generate data
    train_x, train_y = generate_sequential_reasoning_data(
        num_samples=800, seq_len=seq_len, input_dim=input_dim, seed=42
    )
    val_x, val_y = generate_sequential_reasoning_data(
        num_samples=200, seq_len=seq_len, input_dim=input_dim, seed=123
    )

    train_dataset = TensorDataset(train_x, train_y)
    val_dataset = TensorDataset(val_x, val_y)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Create model
    model = RelationalRNN(
        input_dim=input_dim,
        num_slots=num_slots,
        slot_dim=slot_dim,
        num_heads=num_heads,
        num_classes=num_classes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Memory slots: {num_slots} x {slot_dim}")
    print(f"Attention heads: {num_heads}")
    print(f"Sequence length: {seq_len}")

    # Training
    print("\nTraining:")
    for epoch in range(25):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x)
                preds = logits.argmax(dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_y.size(0)

        train_acc = correct / total
        val_acc = val_correct / val_total
        avg_loss = total_loss / len(train_loader)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print("\nDemo complete!")
