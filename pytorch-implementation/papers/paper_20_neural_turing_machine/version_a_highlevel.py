"""
Paper 20: Neural Turing Machines
Version A: High-Level PyTorch Implementation

Implements the Neural Turing Machine (NTM) using standard PyTorch modules.
The NTM augments a neural network with external memory, enabling it to learn
simple algorithms like copying sequences.

Architecture:
    1. Controller (LSTM) - processes input and produces control signals
    2. Memory - external matrix of shape (N, M) where N=num_slots, M=slot_size
    3. ReadHead - content-based + location-based addressing to read from memory
    4. WriteHead - erase + add operations to write to memory
    5. NTM - full model combining controller + memory + heads

The addressing mechanism uses:
    - Content addressing: cosine similarity between key and memory rows -> softmax
    - Location addressing: shift convolution + sharpening

Input shapes for copy task:
    Input: (batch, seq_len, input_dim+1) where +1 is the delimiter channel
    Output: (batch, seq_len, input_dim) reconstructed sequence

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
# Section 1: Memory Module
# ============================================================================

class Memory(nn.Module):
    """
    External memory bank for the NTM.

    Maintains a memory matrix of shape (batch, N, M) where:
        N = number of memory slots
        M = size of each memory slot

    The memory is initialized to small random values at the start of each
    sequence to avoid symmetry problems.
    """

    def __init__(self, num_slots: int, slot_size: int):
        super().__init__()
        self.N = num_slots
        self.M = slot_size
        # Learnable initial memory bias
        self.mem_bias = nn.Parameter(torch.randn(num_slots, slot_size) * 0.01)

    def init_memory(self, batch_size: int) -> torch.Tensor:
        """Initialize memory for a new sequence. Shape: (batch, N, M)"""
        return self.mem_bias.unsqueeze(0).expand(batch_size, -1, -1).clone()

    def read(self, memory: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Read from memory using attention weights.

        Args:
            memory: (batch, N, M) memory matrix
            weights: (batch, N) read weights (sum to 1)

        Returns:
            read_vector: (batch, M)
        """
        # weights: (batch, 1, N) @ memory: (batch, N, M) -> (batch, 1, M)
        return torch.bmm(weights.unsqueeze(1), memory).squeeze(1)

    def write(self, memory: torch.Tensor, weights: torch.Tensor,
              erase: torch.Tensor, add: torch.Tensor) -> torch.Tensor:
        """
        Write to memory using erase-then-add mechanism.

        Args:
            memory: (batch, N, M) current memory
            weights: (batch, N) write weights
            erase: (batch, M) erase vector (sigmoid, in [0,1])
            add: (batch, M) add vector

        Returns:
            new_memory: (batch, N, M)
        """
        # Erase: M_t = M_{t-1} * (1 - w_t * e_t^T)
        erase_matrix = torch.bmm(weights.unsqueeze(2), erase.unsqueeze(1))
        memory = memory * (1 - erase_matrix)

        # Add: M_t = M_t + w_t * a_t^T
        add_matrix = torch.bmm(weights.unsqueeze(2), add.unsqueeze(1))
        memory = memory + add_matrix

        return memory


# ============================================================================
# Section 2: Addressing Mechanism
# ============================================================================

class AddressingHead(nn.Module):
    """
    Content + Location based addressing mechanism.

    Produces attention weights over memory slots using:
        1. Content addressing: cosine similarity with a key vector
        2. Interpolation gate: blend content weights with previous weights
        3. Shift convolution: allow limited location-based shifting
        4. Sharpening: focus the distribution

    Args:
        controller_dim: Size of controller output
        num_slots: Number of memory slots (N)
        slot_size: Size of each memory slot (M)
        shift_range: Range of allowed shifts (default 1 for {-1, 0, +1})
    """

    def __init__(self, controller_dim: int, num_slots: int, slot_size: int,
                 shift_range: int = 1):
        super().__init__()
        self.N = num_slots
        self.M = slot_size
        self.shift_range = shift_range
        num_shifts = 2 * shift_range + 1  # e.g., 3 for {-1, 0, 1}

        # Key vector for content addressing
        self.key_layer = nn.Linear(controller_dim, slot_size)
        # Key strength (beta)
        self.beta_layer = nn.Linear(controller_dim, 1)
        # Interpolation gate (g)
        self.gate_layer = nn.Linear(controller_dim, 1)
        # Shift weights
        self.shift_layer = nn.Linear(controller_dim, num_shifts)
        # Sharpening (gamma)
        self.gamma_layer = nn.Linear(controller_dim, 1)

    def forward(self, controller_out: torch.Tensor, memory: torch.Tensor,
                prev_weights: torch.Tensor) -> torch.Tensor:
        """
        Compute addressing weights.

        Args:
            controller_out: (batch, controller_dim) controller output
            memory: (batch, N, M) current memory
            prev_weights: (batch, N) previous attention weights

        Returns:
            weights: (batch, N) new attention weights
        """
        # 1. Content addressing
        key = self.key_layer(controller_out)  # (batch, M)
        beta = F.softplus(self.beta_layer(controller_out))  # (batch, 1)

        # Cosine similarity
        key_expanded = key.unsqueeze(1)  # (batch, 1, M)
        sim = F.cosine_similarity(key_expanded, memory, dim=2)  # (batch, N)
        content_weights = F.softmax(beta * sim, dim=1)  # (batch, N)

        # 2. Interpolation
        gate = torch.sigmoid(self.gate_layer(controller_out))  # (batch, 1)
        gated_weights = gate * content_weights + (1 - gate) * prev_weights

        # 3. Convolutional shift
        shift = F.softmax(self.shift_layer(controller_out), dim=1)  # (batch, num_shifts)
        shifted_weights = self._circular_conv(gated_weights, shift)

        # 4. Sharpening
        gamma = 1 + F.softplus(self.gamma_layer(controller_out))  # (batch, 1), >= 1
        sharp_weights = shifted_weights ** gamma
        weights = sharp_weights / (sharp_weights.sum(dim=1, keepdim=True) + 1e-8)

        return weights

    def _circular_conv(self, weights: torch.Tensor,
                       shift: torch.Tensor) -> torch.Tensor:
        """
        Circular convolution for shift operation.

        Args:
            weights: (batch, N)
            shift: (batch, num_shifts)

        Returns:
            shifted: (batch, N)
        """
        batch_size = weights.size(0)
        # Pad weights circularly
        # Use manual convolution for clarity
        shifted = torch.zeros_like(weights)
        for s in range(2 * self.shift_range + 1):
            offset = s - self.shift_range
            shifted += shift[:, s:s+1] * torch.roll(weights, shifts=offset, dims=1)
        return shifted


# ============================================================================
# Section 3: NTM Controller
# ============================================================================

class NTMController(nn.Module):
    """
    LSTM controller for the NTM.

    Takes input concatenated with read vector and produces:
        - Controller output (for addressing)
        - Output logits

    Args:
        input_dim: Dimension of input at each timestep
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)

    def forward(self, x: torch.Tensor,
                state: tuple) -> tuple[torch.Tensor, tuple]:
        """
        Args:
            x: (batch, 1, input_dim + read_size) single timestep input
            state: (h, c) each (num_layers, batch, hidden_dim)

        Returns:
            output: (batch, hidden_dim) controller output
            new_state: updated LSTM state
        """
        out, new_state = self.lstm(x, state)
        return out.squeeze(1), new_state

    def init_state(self, batch_size: int) -> tuple:
        """Initialize LSTM state."""
        device = next(self.parameters()).device
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h, c)


# ============================================================================
# Section 4: Full NTM Model
# ============================================================================

class NeuralTuringMachine(nn.Module):
    """
    Neural Turing Machine combining controller, memory, and read/write heads.

    Architecture:
        Input -> [concat with read_vector] -> Controller (LSTM)
              -> Read head (addressing) -> read from memory
              -> Write head (addressing) -> write to memory
              -> Output layer -> predictions

    Args:
        input_dim: Input dimension per timestep
        output_dim: Output dimension per timestep
        controller_dim: LSTM hidden size
        num_slots: Number of memory slots (N)
        slot_size: Memory slot size (M)
        num_read_heads: Number of read heads
        num_write_heads: Number of write heads
    """

    def __init__(self, input_dim: int, output_dim: int, controller_dim: int = 128,
                 num_slots: int = 64, slot_size: int = 20,
                 num_read_heads: int = 1, num_write_heads: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.controller_dim = controller_dim
        self.num_slots = num_slots
        self.slot_size = slot_size

        # Controller takes input + read vectors
        controller_input_dim = input_dim + num_read_heads * slot_size
        self.controller = NTMController(controller_input_dim, controller_dim)

        # Memory
        self.memory = Memory(num_slots, slot_size)

        # Read heads
        self.read_heads = nn.ModuleList([
            AddressingHead(controller_dim, num_slots, slot_size)
            for _ in range(num_read_heads)
        ])

        # Write heads
        self.write_heads = nn.ModuleList([
            AddressingHead(controller_dim, num_slots, slot_size)
            for _ in range(num_write_heads)
        ])

        # Write head additional layers (erase and add vectors)
        self.erase_layers = nn.ModuleList([
            nn.Linear(controller_dim, slot_size)
            for _ in range(num_write_heads)
        ])
        self.add_layers = nn.ModuleList([
            nn.Linear(controller_dim, slot_size)
            for _ in range(num_write_heads)
        ])

        # Output layer
        self.output_layer = nn.Linear(
            controller_dim + num_read_heads * slot_size, output_dim
        )

        self.num_read_heads = num_read_heads
        self.num_write_heads = num_write_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process full sequence through NTM.

        Args:
            x: (batch, seq_len, input_dim) input sequence

        Returns:
            outputs: (batch, seq_len, output_dim) output sequence
        """
        batch_size, seq_len, _ = x.size()
        device = x.device

        # Initialize state
        mem = self.memory.init_memory(batch_size).to(device)
        ctrl_state = self.controller.init_state(batch_size)

        # Initialize read weights and vectors
        read_weights = [
            torch.zeros(batch_size, self.num_slots, device=device)
            for _ in range(self.num_read_heads)
        ]
        # Set initial focus on first slot
        for rw in read_weights:
            rw[:, 0] = 1.0

        write_weights = [
            torch.zeros(batch_size, self.num_slots, device=device)
            for _ in range(self.num_write_heads)
        ]
        for ww in write_weights:
            ww[:, 0] = 1.0

        read_vectors = [
            torch.zeros(batch_size, self.slot_size, device=device)
            for _ in range(self.num_read_heads)
        ]

        outputs = []

        for t in range(seq_len):
            # Concatenate input with read vectors
            x_t = x[:, t, :]  # (batch, input_dim)
            ctrl_input = torch.cat([x_t] + read_vectors, dim=1)
            ctrl_input = ctrl_input.unsqueeze(1)  # (batch, 1, dim)

            # Controller
            ctrl_out, ctrl_state = self.controller(ctrl_input, ctrl_state)

            # Write to memory
            for i, (head, erase_layer, add_layer) in enumerate(
                zip(self.write_heads, self.erase_layers, self.add_layers)
            ):
                write_weights[i] = head(ctrl_out, mem, write_weights[i])
                erase = torch.sigmoid(erase_layer(ctrl_out))
                add = torch.tanh(add_layer(ctrl_out))
                mem = self.memory.write(mem, write_weights[i], erase, add)

            # Read from memory
            for i, head in enumerate(self.read_heads):
                read_weights[i] = head(ctrl_out, mem, read_weights[i])
                read_vectors[i] = self.memory.read(mem, read_weights[i])

            # Output
            out = torch.cat([ctrl_out] + read_vectors, dim=1)
            out = self.output_layer(out)
            outputs.append(out)

        return torch.stack(outputs, dim=1)  # (batch, seq_len, output_dim)


# ============================================================================
# Section 5: Copy Task
# ============================================================================

def generate_copy_data(batch_size: int, seq_len: int, input_dim: int,
                       device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate data for the copy task.

    The input is a sequence of random binary vectors followed by a delimiter,
    then zeros. The target is to reproduce the original sequence.

    Input format: [seq, delimiter, zeros] shape (batch, 2*seq_len+1, input_dim+1)
    Target format: [zeros, sequence] shape (batch, 2*seq_len+1, input_dim)
    """
    # Random binary sequence
    seq = torch.randint(0, 2, (batch_size, seq_len, input_dim),
                        dtype=torch.float32, device=device)

    # Input: sequence + delimiter + blank
    # Add delimiter channel (extra dim)
    input_seq = torch.zeros(batch_size, 2 * seq_len + 1, input_dim + 1, device=device)
    input_seq[:, :seq_len, :input_dim] = seq
    input_seq[:, seq_len, input_dim] = 1.0  # Delimiter

    # Target: blank during input phase, then reproduce sequence
    target = torch.zeros(batch_size, 2 * seq_len + 1, input_dim, device=device)
    target[:, seq_len + 1:, :] = seq

    return input_seq, target


def demo_copy_task():
    """Train the NTM on the copy task."""
    print("=" * 70)
    print("Neural Turing Machine - Copy Task Demo")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Hyperparameters
    input_dim = 8
    seq_len = 5
    controller_dim = 100
    num_slots = 32
    slot_size = 20
    lr = 1e-3
    num_steps = 500

    # Create model
    model = NeuralTuringMachine(
        input_dim=input_dim + 1,  # +1 for delimiter channel
        output_dim=input_dim,
        controller_dim=controller_dim,
        num_slots=num_slots,
        slot_size=slot_size,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")
    print(f"Sequence length: {seq_len}")
    print(f"Input dimension: {input_dim}")
    print(f"Memory: {num_slots} slots x {slot_size} dims")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    # Training
    print(f"\nTraining for {num_steps} steps...")
    model.train()
    for step in range(num_steps):
        inputs, targets = generate_copy_data(32, seq_len, input_dim, device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if (step + 1) % 100 == 0:
            # Compute bit accuracy
            predictions = (torch.sigmoid(outputs) > 0.5).float()
            # Only look at the output phase (after delimiter)
            pred_phase = predictions[:, seq_len + 1:, :]
            target_phase = targets[:, seq_len + 1:, :]
            accuracy = (pred_phase == target_phase).float().mean().item()
            print(f"  Step {step+1}/{num_steps} | Loss: {loss.item():.4f} | "
                  f"Bit accuracy: {accuracy:.4f}")

    # Test
    print("\nTesting on new sequences...")
    model.eval()
    with torch.no_grad():
        test_input, test_target = generate_copy_data(1, seq_len, input_dim, device)
        test_output = model(test_input)
        predictions = (torch.sigmoid(test_output) > 0.5).float()

        print(f"\nInput sequence (first 3 dims shown):")
        print(f"  {test_input[0, :seq_len, :3].cpu().numpy()}")
        print(f"\nTarget output (first 3 dims):")
        print(f"  {test_target[0, seq_len+1:, :3].cpu().numpy()}")
        print(f"\nPredicted output (first 3 dims):")
        print(f"  {predictions[0, seq_len+1:, :3].cpu().numpy()}")

        pred_phase = predictions[:, seq_len + 1:, :]
        target_phase = test_target[:, seq_len + 1:, :]
        accuracy = (pred_phase == target_phase).float().mean().item()
        print(f"\nFinal bit accuracy: {accuracy:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    demo_copy_task()
