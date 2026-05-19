"""
Paper 20: Neural Turing Machines
Version B: From-Scratch PyTorch Implementation

Builds every NTM component from fundamental operations:
    1. ContentAddressing - cosine similarity between key and memory rows -> softmax
    2. LocationAddressing - shift convolution + sharpening
    3. ReadHead - combines content + location addressing to produce read vector
    4. WriteHead - erase + add operations on memory
    5. NTMCell - controller + memory + heads for one timestep
    6. NTMScratch - full model unrolled over sequence

The NTM can learn algorithmic tasks by reading/writing to external memory.
This implementation closely follows the original paper's addressing mechanism.

Copy Task:
    Input: (batch, 2*T+1, input_dim+1) - sequence, delimiter, blank
    Output: (batch, 2*T+1, input_dim) - blank, then reproduced sequence

Reference: Graves et al., "Neural Turing Machines" (2014)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================================
# Section 1: Content Addressing
# ============================================================================

class ContentAddressing(nn.Module):
    """
    Content-based addressing mechanism.

    Computes attention weights over memory slots based on cosine similarity
    between a key vector and each memory row, scaled by key strength (beta).

    w_c(i) = softmax(beta * cosine_sim(key, M[i]))

    Args:
        None (pure functional)

    Input:
        key: (batch, M) query key vector
        memory: (batch, N, M) memory matrix
        beta: (batch, 1) key strength (sharpness)

    Output:
        weights: (batch, N) content-based attention weights
    """

    def forward(self, key: torch.Tensor, memory: torch.Tensor,
                beta: torch.Tensor) -> torch.Tensor:
        # Compute cosine similarity manually
        # key: (batch, 1, M), memory: (batch, N, M)
        key_expanded = key.unsqueeze(1)  # (batch, 1, M)

        # Normalize
        key_norm = key_expanded / (key_expanded.norm(dim=2, keepdim=True) + 1e-8)
        mem_norm = memory / (memory.norm(dim=2, keepdim=True) + 1e-8)

        # Cosine similarity: (batch, N)
        similarity = (key_norm * mem_norm).sum(dim=2)

        # Scale by beta and softmax
        weights = F.softmax(beta * similarity, dim=1)
        return weights


# ============================================================================
# Section 2: Location Addressing
# ============================================================================

class LocationAddressing(nn.Module):
    """
    Location-based addressing mechanism.

    Applies three operations in sequence:
        1. Interpolation: blend content weights with previous weights using gate g
        2. Circular shift: convolve with shift distribution
        3. Sharpening: raise to power gamma and renormalize

    Args:
        num_slots: Number of memory slots (N)
        shift_range: Range of shift kernel (default 1 for 3-way shift)

    Input:
        content_weights: (batch, N) from content addressing
        prev_weights: (batch, N) from previous timestep
        gate: (batch, 1) interpolation gate in [0,1]
        shift: (batch, 2*shift_range+1) shift distribution
        gamma: (batch, 1) sharpening factor >= 1

    Output:
        weights: (batch, N) final addressing weights
    """

    def __init__(self, num_slots: int, shift_range: int = 1):
        super().__init__()
        self.N = num_slots
        self.shift_range = shift_range

    def forward(self, content_weights: torch.Tensor,
                prev_weights: torch.Tensor,
                gate: torch.Tensor,
                shift: torch.Tensor,
                gamma: torch.Tensor) -> torch.Tensor:
        # Step 1: Interpolation
        gated = gate * content_weights + (1.0 - gate) * prev_weights

        # Step 2: Circular convolution (shift)
        shifted = self._circular_conv(gated, shift)

        # Step 3: Sharpening
        sharp = shifted ** gamma
        weights = sharp / (sharp.sum(dim=1, keepdim=True) + 1e-8)

        return weights

    def _circular_conv(self, weights: torch.Tensor,
                       shift: torch.Tensor) -> torch.Tensor:
        """
        Perform circular convolution for shifting.

        For each shift position s in {-shift_range, ..., +shift_range},
        multiply the shifted weights by the corresponding shift probability.
        """
        batch_size = weights.size(0)
        result = torch.zeros_like(weights)

        for s_idx in range(2 * self.shift_range + 1):
            offset = s_idx - self.shift_range  # e.g., -1, 0, 1
            # Circular shift
            rolled = torch.roll(weights, shifts=int(offset), dims=1)
            result = result + shift[:, s_idx:s_idx+1] * rolled

        return result


# ============================================================================
# Section 3: Read Head
# ============================================================================

class ReadHead(nn.Module):
    """
    NTM Read Head: combines content + location addressing to read from memory.

    The read head generates addressing parameters from the controller output,
    computes attention weights over memory, and returns the weighted sum
    (the read vector).

    Args:
        controller_dim: Size of controller output
        num_slots: Number of memory slots (N)
        slot_size: Size of each slot (M)
        shift_range: Shift range for location addressing

    Forward:
        controller_out: (batch, controller_dim)
        memory: (batch, N, M)
        prev_weights: (batch, N)
    Returns:
        read_vector: (batch, M)
        new_weights: (batch, N)
    """

    def __init__(self, controller_dim: int, num_slots: int, slot_size: int,
                 shift_range: int = 1):
        super().__init__()
        self.slot_size = slot_size
        num_shifts = 2 * shift_range + 1

        # Parameter generators from controller output
        self.key_proj = nn.Linear(controller_dim, slot_size)
        self.beta_proj = nn.Linear(controller_dim, 1)
        self.gate_proj = nn.Linear(controller_dim, 1)
        self.shift_proj = nn.Linear(controller_dim, num_shifts)
        self.gamma_proj = nn.Linear(controller_dim, 1)

        # Addressing modules
        self.content_addressing = ContentAddressing()
        self.location_addressing = LocationAddressing(num_slots, shift_range)

    def forward(self, controller_out: torch.Tensor, memory: torch.Tensor,
                prev_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Generate addressing parameters
        key = torch.tanh(self.key_proj(controller_out))         # (batch, M)
        beta = F.softplus(self.beta_proj(controller_out))        # (batch, 1)
        gate = torch.sigmoid(self.gate_proj(controller_out))     # (batch, 1)
        shift = F.softmax(self.shift_proj(controller_out), dim=1)  # (batch, 3)
        gamma = 1.0 + F.softplus(self.gamma_proj(controller_out))  # (batch, 1) >= 1

        # Content addressing
        content_w = self.content_addressing(key, memory, beta)

        # Location addressing (interpolation + shift + sharpen)
        weights = self.location_addressing(content_w, prev_weights, gate, shift, gamma)

        # Read: weighted sum of memory rows
        # weights: (batch, N) -> (batch, 1, N) @ memory: (batch, N, M) -> (batch, M)
        read_vector = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)

        return read_vector, weights


# ============================================================================
# Section 4: Write Head
# ============================================================================

class WriteHead(nn.Module):
    """
    NTM Write Head: erase + add operations on memory.

    The write head first erases from memory locations specified by the weights,
    then adds new content. This allows both overwriting and incremental updating.

    Erase: M_t = M_{t-1} * (1 - w_t * e_t^T)
    Add:   M_t = M_t + w_t * a_t^T

    Args:
        controller_dim: Size of controller output
        num_slots: Number of memory slots (N)
        slot_size: Size of each slot (M)
        shift_range: Shift range for location addressing

    Forward:
        controller_out: (batch, controller_dim)
        memory: (batch, N, M)
        prev_weights: (batch, N)
    Returns:
        new_memory: (batch, N, M)
        new_weights: (batch, N)
    """

    def __init__(self, controller_dim: int, num_slots: int, slot_size: int,
                 shift_range: int = 1):
        super().__init__()
        self.slot_size = slot_size
        num_shifts = 2 * shift_range + 1

        # Addressing parameters
        self.key_proj = nn.Linear(controller_dim, slot_size)
        self.beta_proj = nn.Linear(controller_dim, 1)
        self.gate_proj = nn.Linear(controller_dim, 1)
        self.shift_proj = nn.Linear(controller_dim, num_shifts)
        self.gamma_proj = nn.Linear(controller_dim, 1)

        # Write parameters
        self.erase_proj = nn.Linear(controller_dim, slot_size)
        self.add_proj = nn.Linear(controller_dim, slot_size)

        # Addressing modules
        self.content_addressing = ContentAddressing()
        self.location_addressing = LocationAddressing(num_slots, shift_range)

    def forward(self, controller_out: torch.Tensor, memory: torch.Tensor,
                prev_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Generate addressing parameters
        key = torch.tanh(self.key_proj(controller_out))
        beta = F.softplus(self.beta_proj(controller_out))
        gate = torch.sigmoid(self.gate_proj(controller_out))
        shift = F.softmax(self.shift_proj(controller_out), dim=1)
        gamma = 1.0 + F.softplus(self.gamma_proj(controller_out))

        # Compute write weights
        content_w = self.content_addressing(key, memory, beta)
        weights = self.location_addressing(content_w, prev_weights, gate, shift, gamma)

        # Generate erase and add vectors
        erase = torch.sigmoid(self.erase_proj(controller_out))  # (batch, M), in [0,1]
        add = torch.tanh(self.add_proj(controller_out))          # (batch, M)

        # Erase: M = M * (1 - w * e^T)
        erase_matrix = torch.bmm(weights.unsqueeze(2), erase.unsqueeze(1))  # (B, N, M)
        new_memory = memory * (1.0 - erase_matrix)

        # Add: M = M + w * a^T
        add_matrix = torch.bmm(weights.unsqueeze(2), add.unsqueeze(1))  # (B, N, M)
        new_memory = new_memory + add_matrix

        return new_memory, weights


# ============================================================================
# Section 5: NTM Cell (one timestep)
# ============================================================================

class NTMCell(nn.Module):
    """
    NTM Cell: processes one timestep.

    Combines controller + memory + read/write heads into a single step:
        1. Concatenate input with previous read vector
        2. Feed through LSTM controller
        3. Write to memory
        4. Read from memory
        5. Produce output

    Args:
        input_dim: Input dimension per timestep
        output_dim: Output dimension per timestep
        controller_dim: LSTM hidden size
        num_slots: Number of memory slots
        slot_size: Memory slot dimension
    """

    def __init__(self, input_dim: int, output_dim: int, controller_dim: int,
                 num_slots: int, slot_size: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.controller_dim = controller_dim
        self.num_slots = num_slots
        self.slot_size = slot_size

        # LSTM controller (input + read_vector -> hidden)
        self.lstm_ih = nn.Linear(input_dim + slot_size, 4 * controller_dim)
        self.lstm_hh = nn.Linear(controller_dim, 4 * controller_dim)

        # Read and write heads
        self.read_head = ReadHead(controller_dim, num_slots, slot_size)
        self.write_head = WriteHead(controller_dim, num_slots, slot_size)

        # Output projection
        self.output_proj = nn.Linear(controller_dim + slot_size, output_dim)

        # Initial memory
        self.mem_init = nn.Parameter(torch.randn(num_slots, slot_size) * 0.01)

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        """Initialize all NTM state for a new sequence."""
        state = {
            'h': torch.zeros(batch_size, self.controller_dim, device=device),
            'c': torch.zeros(batch_size, self.controller_dim, device=device),
            'memory': self.mem_init.unsqueeze(0).expand(batch_size, -1, -1).clone(),
            'read_vector': torch.zeros(batch_size, self.slot_size, device=device),
            'read_weights': torch.zeros(batch_size, self.num_slots, device=device),
            'write_weights': torch.zeros(batch_size, self.num_slots, device=device),
        }
        # Initialize weights to focus on first slot
        state['read_weights'][:, 0] = 1.0
        state['write_weights'][:, 0] = 1.0
        return state

    def forward(self, x_t: torch.Tensor, state: dict) -> tuple[torch.Tensor, dict]:
        """
        Process one timestep.

        Args:
            x_t: (batch, input_dim) input at current timestep
            state: dict with keys h, c, memory, read_vector, read_weights, write_weights

        Returns:
            output: (batch, output_dim) output for this timestep
            new_state: updated state dict
        """
        h_prev = state['h']
        c_prev = state['c']
        memory = state['memory']
        read_vector = state['read_vector']
        read_weights = state['read_weights']
        write_weights = state['write_weights']

        # LSTM step (manual for clarity)
        lstm_input = torch.cat([x_t, read_vector], dim=1)  # (batch, input+slot)
        gates = self.lstm_ih(lstm_input) + self.lstm_hh(h_prev)  # (batch, 4*hidden)

        # Split into 4 gates
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)
        i_gate = torch.sigmoid(i_gate)
        f_gate = torch.sigmoid(f_gate)
        g_gate = torch.tanh(g_gate)
        o_gate = torch.sigmoid(o_gate)

        c_new = f_gate * c_prev + i_gate * g_gate
        h_new = o_gate * torch.tanh(c_new)

        # Write to memory
        new_memory, new_write_weights = self.write_head(h_new, memory, write_weights)

        # Read from memory
        new_read_vector, new_read_weights = self.read_head(h_new, new_memory, read_weights)

        # Output
        output = self.output_proj(torch.cat([h_new, new_read_vector], dim=1))

        new_state = {
            'h': h_new,
            'c': c_new,
            'memory': new_memory,
            'read_vector': new_read_vector,
            'read_weights': new_read_weights,
            'write_weights': new_write_weights,
        }

        return output, new_state


# ============================================================================
# Section 6: Full NTM Model
# ============================================================================

class NTMScratch(nn.Module):
    """
    Full Neural Turing Machine (from scratch).

    Unrolls NTMCell over the sequence length to process full sequences.
    Used for tasks like copying, sorting, and associative recall.

    Args:
        input_dim: Input dimension per timestep
        output_dim: Output dimension per timestep
        controller_dim: LSTM hidden size (default 100)
        num_slots: Number of memory locations (default 32)
        slot_size: Size of each memory vector (default 20)
    """

    def __init__(self, input_dim: int, output_dim: int, controller_dim: int = 100,
                 num_slots: int = 32, slot_size: int = 20):
        super().__init__()
        self.cell = NTMCell(input_dim, output_dim, controller_dim, num_slots, slot_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim) full input sequence

        Returns:
            outputs: (batch, seq_len, output_dim) full output sequence
        """
        batch_size, seq_len, _ = x.size()
        state = self.cell.init_state(batch_size, x.device)

        outputs = []
        for t in range(seq_len):
            out_t, state = self.cell(x[:, t, :], state)
            outputs.append(out_t)

        return torch.stack(outputs, dim=1)


# ============================================================================
# Section 7: Copy Task Data Generation
# ============================================================================

def generate_copy_data(batch_size: int, seq_len: int, input_dim: int,
                       device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate copy task data (synthetic).

    Format:
        Input:  [random_seq (T steps), delimiter (1 step), zeros (T steps)]
        Target: [zeros (T+1 steps), random_seq (T steps)]

    Total length: 2*T + 1
    Input channels: input_dim + 1 (extra for delimiter flag)
    Output channels: input_dim
    """
    seq = torch.randint(0, 2, (batch_size, seq_len, input_dim),
                        dtype=torch.float32, device=device)

    total_len = 2 * seq_len + 1
    inputs = torch.zeros(batch_size, total_len, input_dim + 1, device=device)
    inputs[:, :seq_len, :input_dim] = seq
    inputs[:, seq_len, input_dim] = 1.0  # Delimiter

    targets = torch.zeros(batch_size, total_len, input_dim, device=device)
    targets[:, seq_len + 1:, :] = seq

    return inputs, targets


# ============================================================================
# Section 8: Verification and Demo
# ============================================================================

def verify_equivalence():
    """
    Verify the from-scratch NTM implementation:
        1. Check output shapes match expectations
        2. Verify content addressing produces valid distributions
        3. Verify location addressing maintains valid weights
        4. Test overfit on a small copy task
    """
    print("=" * 70)
    print("NTM From-Scratch: Verification")
    print("=" * 70)

    device = torch.device("cpu")
    batch_size = 4
    num_slots = 16
    slot_size = 10
    controller_dim = 64

    # Test 1: Content Addressing shapes
    print("\n[Test 1] Content Addressing")
    ca = ContentAddressing()
    key = torch.randn(batch_size, slot_size)
    memory = torch.randn(batch_size, num_slots, slot_size)
    beta = torch.ones(batch_size, 1) * 5.0

    weights = ca(key, memory, beta)
    assert weights.shape == (batch_size, num_slots), \
        f"Expected ({batch_size}, {num_slots}), got {weights.shape}"
    assert torch.allclose(weights.sum(dim=1), torch.ones(batch_size), atol=1e-5), \
        "Content weights do not sum to 1"
    print(f"  Shape: {weights.shape} -> OK")
    print(f"  Sum: {weights.sum(dim=1).mean().item():.6f} -> OK (should be 1.0)")

    # Test 2: Location Addressing
    print("\n[Test 2] Location Addressing")
    la = LocationAddressing(num_slots, shift_range=1)
    content_w = torch.softmax(torch.randn(batch_size, num_slots), dim=1)
    prev_w = torch.softmax(torch.randn(batch_size, num_slots), dim=1)
    gate = torch.tensor([[0.7]] * batch_size)
    shift = torch.softmax(torch.randn(batch_size, 3), dim=1)
    gamma = torch.ones(batch_size, 1) * 2.0

    loc_weights = la(content_w, prev_w, gate, shift, gamma)
    assert loc_weights.shape == (batch_size, num_slots)
    assert torch.allclose(loc_weights.sum(dim=1), torch.ones(batch_size), atol=1e-4)
    print(f"  Shape: {loc_weights.shape} -> OK")
    print(f"  Sum: {loc_weights.sum(dim=1).mean().item():.6f} -> OK")

    # Test 3: Full NTM forward pass shape
    print("\n[Test 3] Full NTM forward pass")
    input_dim = 8
    seq_len = 5
    total_len = 2 * seq_len + 1

    model = NTMScratch(
        input_dim=input_dim + 1,
        output_dim=input_dim,
        controller_dim=controller_dim,
        num_slots=num_slots,
        slot_size=slot_size,
    )

    x = torch.randn(batch_size, total_len, input_dim + 1)
    out = model(x)
    assert out.shape == (batch_size, total_len, input_dim), \
        f"Expected ({batch_size}, {total_len}, {input_dim}), got {out.shape}"
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {out.shape} -> OK")

    # Test 4: Overfit on a tiny copy task
    print("\n[Test 4] Overfit on small copy task")
    input_dim = 4
    seq_len = 3
    total_len = 2 * seq_len + 1

    model = NTMScratch(
        input_dim=input_dim + 1,
        output_dim=input_dim,
        controller_dim=64,
        num_slots=16,
        slot_size=10,
    )

    # Fixed training example
    torch.manual_seed(42)
    train_input, train_target = generate_copy_data(8, seq_len, input_dim, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    losses = []
    for step in range(300):
        output = model(train_input)
        loss = criterion(output, train_target)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(loss.item())

    initial_loss = losses[0]
    final_loss = losses[-1]
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss:   {final_loss:.4f}")
    assert final_loss < initial_loss * 0.5, \
        f"Model did not learn: {final_loss:.4f} >= {initial_loss * 0.5:.4f}"
    print(f"  Loss reduced by {(1 - final_loss/initial_loss)*100:.1f}% -> OK")

    # Check accuracy
    model.eval()
    with torch.no_grad():
        output = model(train_input)
        preds = (torch.sigmoid(output) > 0.5).float()
        pred_phase = preds[:, seq_len + 1:, :]
        target_phase = train_target[:, seq_len + 1:, :]
        accuracy = (pred_phase == target_phase).float().mean().item()
    print(f"  Bit accuracy: {accuracy:.4f}")

    print("\n" + "=" * 70)
    print("All verification tests PASSED")
    print("=" * 70)


def demo():
    """Train from-scratch NTM on copy task."""
    print("\n" + "=" * 70)
    print("NTM From-Scratch: Copy Task Training")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    input_dim = 8
    seq_len = 5
    total_len = 2 * seq_len + 1

    model = NTMScratch(
        input_dim=input_dim + 1,
        output_dim=input_dim,
        controller_dim=100,
        num_slots=32,
        slot_size=20,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    print(f"Task: Copy {seq_len}-step sequence of {input_dim}-bit vectors")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for step in range(500):
        inputs, targets = generate_copy_data(32, seq_len, input_dim, device)
        output = model(inputs)
        loss = criterion(output, targets)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if (step + 1) % 100 == 0:
            with torch.no_grad():
                preds = (torch.sigmoid(output) > 0.5).float()
                pred_phase = preds[:, seq_len + 1:, :]
                target_phase = targets[:, seq_len + 1:, :]
                acc = (pred_phase == target_phase).float().mean().item()
            print(f"  Step {step+1}/500 | Loss: {loss.item():.4f} | Accuracy: {acc:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    verify_equivalence()
    demo()
