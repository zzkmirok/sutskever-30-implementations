"""
Paper 18: Relational Memory Core (Relational RNN)
Version B: From-Scratch PyTorch Implementation

Builds the Relational Memory Core from primitive components:
    1. MultiHeadAttention: from-scratch multi-head self-attention
    2. RelationalMemoryCore: memory matrix with attention + LSTM gating
    3. RelationalRNNScratch: full model for sequence classification

The Relational Memory Core maintains a set of memory vectors (slots) that
interact through self-attention at each timestep. This allows the model to:
    - Store multiple pieces of information in separate slots
    - Update memories based on their RELATIONSHIPS (via attention)
    - Gate updates using LSTM-style forget/input/output gates

Input: (batch_size, seq_len, input_dim) sequential features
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
# Section 1: Multi-Head Attention (from scratch)
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention from scratch.

    Computes attention in parallel across multiple heads, each operating
    on a d_k = d_model // num_heads dimensional subspace.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Args:
        d_model: Total model dimension.
        num_heads: Number of parallel attention heads.

    Input: Q, K, V each (batch, seq_len, d_model)
    Output: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Projection weights (no bias for simplicity)
        self.W_q = nn.Parameter(torch.empty(d_model, d_model))
        self.W_k = nn.Parameter(torch.empty(d_model, d_model))
        self.W_v = nn.Parameter(torch.empty(d_model, d_model))
        self.W_o = nn.Parameter(torch.empty(d_model, d_model))

        # Initialize
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, Q: torch.Tensor, K: torch.Tensor,
                V: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-head attention.

        Args:
            Q: (B, T, d_model) query.
            K: (B, S, d_model) key.
            V: (B, S, d_model) value.

        Returns:
            (B, T, d_model) attention output.
        """
        batch_size = Q.size(0)

        # Linear projections: (B, T/S, d_model) -> (B, T/S, d_model)
        Q_proj = Q @ self.W_q
        K_proj = K @ self.W_k
        V_proj = V @ self.W_v

        # Reshape to (B, num_heads, T/S, d_k)
        Q_proj = Q_proj.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K_proj = K_proj.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V_proj = V_proj.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        # scores: (B, H, T, S)
        scores = torch.matmul(Q_proj, K_proj.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)

        # Weighted sum: (B, H, T, d_k)
        attn_output = torch.matmul(attn_weights, V_proj)

        # Concatenate heads: (B, T, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        # Output projection
        output = attn_output @ self.W_o

        return output


# ============================================================================
# Section 2: Relational Memory Core (from scratch)
# ============================================================================

class RelationalMemoryCoreScratch(nn.Module):
    """
    Relational Memory Core built from scratch.

    Maintains a memory matrix of shape (num_slots, slot_dim) and updates it
    at each timestep using:
        1. Input projection: map input to slot dimension
        2. Self-attention: memory slots interact (relational reasoning)
        3. LSTM gating: control what to remember/forget/output

    The self-attention allows each memory slot to "see" all other slots,
    enabling relational reasoning about stored information.

    Args:
        input_dim: Input dimension per timestep.
        num_slots: Number of memory slots.
        slot_dim: Dimension of each memory slot.
        num_heads: Number of attention heads.

    State: (batch_size, num_slots, slot_dim) memory matrix
    """

    def __init__(self, input_dim: int, num_slots: int = 4,
                 slot_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_heads = num_heads

        # Input projection to slot dimension
        self.W_input = nn.Parameter(torch.empty(input_dim, slot_dim))
        self.b_input = nn.Parameter(torch.zeros(slot_dim))
        nn.init.xavier_uniform_(self.W_input)

        # Multi-head self-attention over memory slots
        self.attention = MultiHeadAttention(slot_dim, num_heads)

        # Layer norms
        self.norm1_weight = nn.Parameter(torch.ones(slot_dim))
        self.norm1_bias = nn.Parameter(torch.zeros(slot_dim))
        self.norm2_weight = nn.Parameter(torch.ones(slot_dim))
        self.norm2_bias = nn.Parameter(torch.zeros(slot_dim))

        # Feed-forward network after attention
        self.W_ff1 = nn.Parameter(torch.empty(slot_dim, slot_dim * 4))
        self.b_ff1 = nn.Parameter(torch.zeros(slot_dim * 4))
        self.W_ff2 = nn.Parameter(torch.empty(slot_dim * 4, slot_dim))
        self.b_ff2 = nn.Parameter(torch.zeros(slot_dim))
        nn.init.xavier_uniform_(self.W_ff1)
        nn.init.xavier_uniform_(self.W_ff2)

        # LSTM-style gates: forget, input, output
        # Computed from [attended_slot; memory_slot]
        self.W_gates = nn.Parameter(torch.empty(2 * slot_dim, 3 * slot_dim))
        self.b_gates = nn.Parameter(torch.zeros(3 * slot_dim))
        nn.init.xavier_uniform_(self.W_gates)

        # Learned initial memory
        self.initial_memory = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.01)

    def _layer_norm(self, x: torch.Tensor, weight: torch.Tensor,
                    bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """
        Manual layer normalization.

        Args:
            x: (..., D) input tensor.
            weight: (D,) scale parameter.
            bias: (D,) shift parameter.

        Returns:
            (..., D) normalized tensor.
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + eps)
        return x_norm * weight + bias

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initialize memory for a batch."""
        return self.initial_memory.expand(batch_size, -1, -1).contiguous().to(device)

    def forward_step(self, x: torch.Tensor,
                     memory: torch.Tensor) -> torch.Tensor:
        """
        Process one timestep.

        Steps:
            1. Project input to slot dimension, prepend as temporary slot
            2. Self-attention over [input_slot; memory_slots]
            3. Layer norm + feed-forward + layer norm
            4. LSTM gating to update memory

        Args:
            x: (B, input_dim) input at this timestep.
            memory: (B, num_slots, slot_dim) current memory.

        Returns:
            (B, num_slots, slot_dim) updated memory.
        """
        batch_size = x.size(0)

        # Step 1: Project input
        x_proj = (x @ self.W_input + self.b_input).unsqueeze(1)  # (B, 1, slot_dim)

        # Prepend input to memory for attention
        memory_augmented = torch.cat([x_proj, memory], dim=1)  # (B, num_slots+1, slot_dim)

        # Step 2: Self-attention
        attended = self.attention(memory_augmented, memory_augmented, memory_augmented)
        attended = self._layer_norm(
            memory_augmented + attended, self.norm1_weight, self.norm1_bias
        )

        # Step 3: Feed-forward
        ff_out = F.relu(attended @ self.W_ff1 + self.b_ff1)
        ff_out = ff_out @ self.W_ff2 + self.b_ff2
        attended = self._layer_norm(
            attended + ff_out, self.norm2_weight, self.norm2_bias
        )

        # Remove input slot
        attended_memory = attended[:, 1:, :]  # (B, num_slots, slot_dim)

        # Step 4: LSTM-style gating
        gate_input = torch.cat([attended_memory, memory], dim=-1)  # (B, num_slots, 2*slot_dim)
        gates = gate_input @ self.W_gates + self.b_gates  # (B, num_slots, 3*slot_dim)

        f_gate, i_gate, o_gate = gates.chunk(3, dim=-1)
        f_gate = torch.sigmoid(f_gate)
        i_gate = torch.sigmoid(i_gate)
        o_gate = torch.sigmoid(o_gate)

        # Candidate from attended output
        candidate = torch.tanh(attended_memory)

        # Update: forget old + input new
        new_memory = f_gate * memory + i_gate * candidate
        new_memory = o_gate * torch.tanh(new_memory)

        return new_memory

    def forward(self, x: torch.Tensor,
                memory: torch.Tensor = None) -> tuple:
        """
        Process full sequence through relational memory.

        Args:
            x: (B, T, input_dim) input sequence.
            memory: Optional (B, num_slots, slot_dim) initial memory.

        Returns:
            outputs: (B, T, num_slots * slot_dim) flattened memory at each step.
            final_memory: (B, num_slots, slot_dim) final memory state.
        """
        batch_size, seq_len, _ = x.shape

        if memory is None:
            memory = self.init_memory(batch_size, x.device)

        outputs = []
        for t in range(seq_len):
            memory = self.forward_step(x[:, t, :], memory)
            outputs.append(memory.reshape(batch_size, -1))

        outputs = torch.stack(outputs, dim=1)
        return outputs, memory


# ============================================================================
# Section 3: Full Relational RNN (from scratch)
# ============================================================================

class RelationalRNNScratch(nn.Module):
    """
    Complete Relational RNN for sequence classification (from scratch).

    Architecture:
        Input sequence -> RelationalMemoryCoreScratch -> Mean pool memory -> Classifier

    The classifier uses the mean of final memory slots, which captures
    the relational structure learned during sequence processing.

    Args:
        input_dim: Input feature dimension per timestep.
        num_slots: Number of memory slots.
        slot_dim: Dimension per memory slot.
        num_heads: Number of attention heads.
        num_classes: Number of output classes.

    Input: (batch_size, seq_len, input_dim)
    Output: (batch_size, num_classes)
    """

    def __init__(self, input_dim: int, num_slots: int = 4,
                 slot_dim: int = 64, num_heads: int = 4,
                 num_classes: int = 2):
        super().__init__()
        self.rmc = RelationalMemoryCoreScratch(
            input_dim=input_dim,
            num_slots=num_slots,
            slot_dim=slot_dim,
            num_heads=num_heads,
        )

        # Classifier: mean pool -> hidden -> output
        self.W_cls1 = nn.Parameter(torch.empty(slot_dim, slot_dim))
        self.b_cls1 = nn.Parameter(torch.zeros(slot_dim))
        self.W_cls2 = nn.Parameter(torch.empty(slot_dim, num_classes))
        self.b_cls2 = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.W_cls1)
        nn.init.xavier_uniform_(self.W_cls2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: process sequence and classify.

        Args:
            x: (B, T, input_dim) input sequence.

        Returns:
            (B, num_classes) classification logits.
        """
        _, final_memory = self.rmc(x)  # (B, num_slots, slot_dim)

        # Mean pool over slots
        pooled = final_memory.mean(dim=1)  # (B, slot_dim)

        # Classify
        h = F.relu(pooled @ self.W_cls1 + self.b_cls1)
        logits = h @ self.W_cls2 + self.b_cls2

        return logits


# ============================================================================
# Section 4: Verification
# ============================================================================

def verify_equivalence():
    """
    Verify RelationalRNNScratch produces correct outputs.

    Tests:
        1. Output shape is correct
        2. Memory updates across timesteps (not static)
        3. Attention modifies memory based on slot interactions
        4. Model can overfit a tiny batch
    """
    print("=" * 60)
    print("Verification: RelationalRNNScratch")
    print("=" * 60)

    torch.manual_seed(42)

    input_dim = 8
    num_slots = 4
    slot_dim = 32
    num_heads = 4
    num_classes = 2
    seq_len = 10

    model = RelationalRNNScratch(
        input_dim=input_dim,
        num_slots=num_slots,
        slot_dim=slot_dim,
        num_heads=num_heads,
        num_classes=num_classes,
    )

    # Test 1: Output shape
    batch_size = 4
    x = torch.randn(batch_size, seq_len, input_dim)
    output = model(x)
    assert output.shape == (batch_size, num_classes), \
        f"Expected {(batch_size, num_classes)}, got {output.shape}"
    print(f"[PASS] Output shape: {output.shape}")

    # Test 2: Memory evolves over time
    model.eval()
    rmc = model.rmc
    memory = rmc.init_memory(1, x.device)
    x_single = torch.randn(1, seq_len, input_dim)

    memories_over_time = [memory.clone()]
    for t in range(seq_len):
        memory = rmc.forward_step(x_single[:, t, :], memory)
        memories_over_time.append(memory.clone())

    # Check that memory changes across timesteps
    diff_0_5 = (memories_over_time[0] - memories_over_time[5]).abs().max().item()
    assert diff_0_5 > 1e-3, f"Memory should change over time, diff={diff_0_5}"
    print(f"[PASS] Memory evolves: diff(t=0, t=5) = {diff_0_5:.4f}")

    # Test 3: Different inputs produce different memory states
    x_a = torch.randn(2, seq_len, input_dim)
    x_b = torch.randn(2, seq_len, input_dim)
    _, mem_a = rmc(x_a)
    _, mem_b = rmc(x_b)
    diff_ab = (mem_a - mem_b).abs().max().item()
    assert diff_ab > 1e-3, f"Different inputs should give different memories, diff={diff_ab}"
    print(f"[PASS] Input-dependent memory: diff = {diff_ab:.4f}")

    # Test 4: Overfit test
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_tiny = torch.randn(8, seq_len, input_dim)
    y_tiny = torch.randint(0, num_classes, (8,))

    initial_loss = None
    for step in range(200):
        logits = model(x_tiny)
        loss = F.cross_entropy(logits, y_tiny)
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.3, \
        f"Failed to overfit: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] Overfit test: loss {initial_loss:.4f} -> {final_loss:.4f}")

    # Test 5: RMC output shape through full sequence
    model.eval()
    outputs, final_mem = rmc(x_single)
    expected_out_shape = (1, seq_len, num_slots * slot_dim)
    assert outputs.shape == expected_out_shape, \
        f"Expected {expected_out_shape}, got {outputs.shape}"
    assert final_mem.shape == (1, num_slots, slot_dim), \
        f"Expected (1, {num_slots}, {slot_dim}), got {final_mem.shape}"
    print(f"[PASS] RMC output shapes: outputs={outputs.shape}, memory={final_mem.shape}")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)


# ============================================================================
# Section 5: Standalone Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed
    set_seed(42)

    # Run verification
    verify_equivalence()
    print()

    # Import data generation from version_a
    from papers.paper_18_relational_rnn.version_a_highlevel import (
        generate_sequential_reasoning_data
    )

    print("=" * 60)
    print("Relational RNN From Scratch - Training Demo")
    print("=" * 60)

    # Configuration
    input_dim = 8
    seq_len = 20
    num_slots = 4
    slot_dim = 32
    num_heads = 4
    num_classes = 2
    batch_size = 32

    # Data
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

    # Model
    model = RelationalRNNScratch(
        input_dim=input_dim,
        num_slots=num_slots,
        slot_dim=slot_dim,
        num_heads=num_heads,
        num_classes=num_classes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Memory: {num_slots} slots x {slot_dim} dim")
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

        if (epoch + 1) % 5 == 0 or epoch == 0:
            train_acc = correct / total
            val_acc = val_correct / val_total
            avg_loss = total_loss / len(train_loader)
            print(f"  Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print("\nDemo complete!")
