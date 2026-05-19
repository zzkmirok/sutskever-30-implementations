"""
Paper 21: Connectionist Temporal Classification (CTC) for Speech Recognition
Version A: High-Level PyTorch Implementation

Uses PyTorch's built-in nn.CTCLoss with a bidirectional LSTM encoder.
CTC allows training sequence-to-sequence models without requiring aligned
input-output pairs -- essential for speech recognition where audio frames
don't correspond 1-to-1 with characters.

Architecture:
    1. BiLSTM encoder: processes audio features bidirectionally
    2. Linear projection: maps encoder output to vocabulary logits
    3. nn.CTCLoss: computes the CTC loss (marginalizes over all alignments)
    4. GreedyDecoder: collapses repeated characters and removes blanks

Key CTC concepts:
    - Blank token (index 0): allows the model to emit "nothing"
    - Many-to-one mapping: "h_e_ll_o" and "hh_eee_l_l_o" both map to "hello"
    - The loss sums over all valid alignments between input and target

Input: (batch, time_steps, feature_dim) synthetic audio features
Output: character sequence predictions

Reference: Graves et al., "Connectionist Temporal Classification" (2006)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================================
# Section 1: BiLSTM Encoder
# ============================================================================

class BiLSTMEncoder(nn.Module):
    """
    Bidirectional LSTM encoder for sequence features.

    Processes the input in both forward and backward directions, concatenating
    the outputs to capture both past and future context at each timestep.

    Args:
        input_dim: Feature dimension of input (e.g., 40 for mel filterbanks)
        hidden_dim: LSTM hidden size per direction
        num_layers: Number of stacked LSTM layers
        dropout: Dropout between LSTM layers

    Input: (batch, time, input_dim)
    Output: (batch, time, 2 * hidden_dim)
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, time, input_dim)
        Returns:
            output: (batch, time, 2*hidden_dim)
        """
        output, _ = self.lstm(x)
        return output


# ============================================================================
# Section 2: CTC Speech Model
# ============================================================================

class CTCSpeechModel(nn.Module):
    """
    Complete CTC-based speech recognition model.

    Architecture:
        Input features -> BiLSTM encoder -> Linear -> Log-softmax -> CTC loss

    The output at each timestep is a probability distribution over the vocabulary
    (characters + blank token). The blank token (index 0) allows the model to
    emit nothing at frames that don't correspond to a character.

    Args:
        input_dim: Audio feature dimension
        hidden_dim: LSTM hidden size per direction
        vocab_size: Number of output classes (characters + blank)
        num_layers: Number of LSTM layers

    Input: (batch, time, input_dim)
    Output: (batch, time, vocab_size) log-probabilities
    """

    def __init__(self, input_dim: int, hidden_dim: int, vocab_size: int,
                 num_layers: int = 3):
        super().__init__()
        self.encoder = BiLSTMEncoder(input_dim, hidden_dim, num_layers)
        self.projection = nn.Linear(2 * hidden_dim, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, time, input_dim)
        Returns:
            log_probs: (batch, time, vocab_size)
        """
        encoded = self.encoder(x)  # (batch, time, 2*hidden)
        logits = self.projection(encoded)  # (batch, time, vocab_size)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs


# ============================================================================
# Section 3: Greedy Decoder
# ============================================================================

class GreedyDecoder:
    """
    Greedy CTC decoder: takes argmax at each timestep, then collapses
    repeated characters and removes blank tokens.

    The blank token is assumed to be at index 0.

    Example:
        Raw output:   [0, 1, 1, 0, 2, 2, 2, 0, 3]
        After collapse: [1, 2, 3]  (remove blanks and repeated)
    """

    def __init__(self, blank_idx: int = 0):
        self.blank_idx = blank_idx

    def decode(self, log_probs: torch.Tensor) -> list[list[int]]:
        """
        Decode a batch of log-probability sequences.

        Args:
            log_probs: (batch, time, vocab_size)

        Returns:
            decoded: list of lists of token indices (one per batch item)
        """
        # Greedy: take argmax at each timestep
        predictions = log_probs.argmax(dim=-1)  # (batch, time)
        batch_size = predictions.size(0)

        decoded = []
        for b in range(batch_size):
            seq = predictions[b].tolist()
            # Collapse repeats and remove blanks
            collapsed = []
            prev = None
            for token in seq:
                if token != prev:
                    if token != self.blank_idx:
                        collapsed.append(token)
                    prev = token
            decoded.append(collapsed)

        return decoded


# ============================================================================
# Section 4: Beam Search Decoder
# ============================================================================

class BeamSearchDecoder:
    """
    Beam search CTC decoder: maintains top-k hypotheses at each timestep.

    More accurate than greedy decoding, especially for longer sequences.

    Args:
        blank_idx: Index of blank token
        beam_width: Number of hypotheses to maintain
    """

    def __init__(self, blank_idx: int = 0, beam_width: int = 10):
        self.blank_idx = blank_idx
        self.beam_width = beam_width

    def decode(self, log_probs: torch.Tensor) -> list[list[int]]:
        """
        Decode a batch using beam search.

        Args:
            log_probs: (batch, time, vocab_size)

        Returns:
            decoded: list of decoded token sequences
        """
        batch_size = log_probs.size(0)
        results = []

        for b in range(batch_size):
            result = self._decode_single(log_probs[b])
            results.append(result)

        return results

    def _decode_single(self, log_probs: torch.Tensor) -> list[int]:
        """
        Beam search for a single sequence.

        Args:
            log_probs: (time, vocab_size) log-probabilities

        Returns:
            best_path: decoded token sequence
        """
        T, V = log_probs.shape

        # Each beam: (prefix_tuple, log_prob_blank, log_prob_non_blank)
        # Using prefix-merging approach
        beams = {(): (0.0, float('-inf'))}  # prefix -> (p_blank, p_non_blank)

        for t in range(T):
            new_beams = {}

            for prefix, (p_b, p_nb) in beams.items():
                # Total probability for this prefix
                p_total = np.logaddexp(p_b, p_nb)

                for c in range(V):
                    p_c = log_probs[t, c].item()

                    if c == self.blank_idx:
                        # Blank extends prefix without changing it
                        new_p_b = p_total + p_c
                        if prefix in new_beams:
                            new_beams[prefix] = (
                                np.logaddexp(new_beams[prefix][0], new_p_b),
                                new_beams[prefix][1]
                            )
                        else:
                            new_beams[prefix] = (new_p_b, float('-inf'))
                    else:
                        # Non-blank character
                        new_prefix = prefix + (c,)

                        if len(prefix) > 0 and c == prefix[-1]:
                            # Same as last character: only extend if preceded by blank
                            new_p_nb = p_b + p_c
                        else:
                            # Different character: extend normally
                            new_p_nb = p_total + p_c

                        if new_prefix in new_beams:
                            new_beams[new_prefix] = (
                                new_beams[new_prefix][0],
                                np.logaddexp(new_beams[new_prefix][1], new_p_nb)
                            )
                        else:
                            new_beams[new_prefix] = (float('-inf'), new_p_nb)

                        # Also keep same prefix if repeated char from non-blank
                        if len(prefix) > 0 and c == prefix[-1]:
                            same_p_nb = p_nb + p_c
                            if prefix in new_beams:
                                new_beams[prefix] = (
                                    new_beams[prefix][0],
                                    np.logaddexp(new_beams[prefix][1], same_p_nb)
                                )
                            else:
                                new_beams[prefix] = (float('-inf'), same_p_nb)

            # Prune to beam_width
            scored = [
                (prefix, np.logaddexp(p_b, p_nb))
                for prefix, (p_b, p_nb) in new_beams.items()
            ]
            scored.sort(key=lambda x: x[1], reverse=True)
            beams = {
                prefix: new_beams[prefix]
                for prefix, _ in scored[:self.beam_width]
            }

        # Return best beam
        best_prefix = max(beams.keys(),
                         key=lambda p: np.logaddexp(beams[p][0], beams[p][1]))
        return list(best_prefix)


# ============================================================================
# Section 5: Data Generation and Training
# ============================================================================

def generate_synthetic_speech_data(batch_size: int, max_time: int,
                                   feature_dim: int, max_label_len: int,
                                   vocab_size: int,
                                   device: torch.device) -> tuple:
    """
    Generate synthetic speech data for CTC training.

    Creates random "audio" features and random "character" targets.
    In real speech recognition, features would be mel spectrograms and
    targets would be character or phoneme sequences.

    Returns:
        features: (batch, max_time, feature_dim)
        targets: (total_targets,) concatenated target sequences
        input_lengths: (batch,) actual length of each input
        target_lengths: (batch,) length of each target sequence
    """
    # Random input features (simulating mel spectrogram)
    features = torch.randn(batch_size, max_time, feature_dim, device=device)

    # Random target sequences (characters, excluding blank=0)
    target_lengths = torch.randint(1, max_label_len + 1, (batch_size,))
    targets = []
    for length in target_lengths:
        # Random tokens from 1 to vocab_size-1 (0 is blank)
        seq = torch.randint(1, vocab_size, (length.item(),))
        targets.append(seq)
    targets = torch.cat(targets).to(device)

    # All inputs have full length in this synthetic setup
    input_lengths = torch.full((batch_size,), max_time, dtype=torch.long)

    return features, targets, input_lengths, target_lengths


def demo():
    """Train a CTC speech model on synthetic data."""
    print("=" * 70)
    print("CTC Speech Recognition - High-Level PyTorch Demo")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Hyperparameters
    feature_dim = 40        # Mel filterbank features
    hidden_dim = 128        # LSTM hidden size
    vocab_size = 28         # 26 letters + space + blank
    num_layers = 2
    max_time = 50           # Audio frames
    max_label_len = 10      # Max target length
    batch_size = 16
    num_steps = 300
    lr = 1e-3

    # Model
    model = CTCSpeechModel(
        input_dim=feature_dim,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
        num_layers=num_layers,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {params:,}")
    print(f"Architecture: BiLSTM ({num_layers} layers, {hidden_dim} hidden) + Linear")
    print(f"Vocab size: {vocab_size} (including blank)")
    print(f"Input: {max_time} frames x {feature_dim} features")

    # Loss and optimizer
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    decoder = GreedyDecoder(blank_idx=0)

    # Training
    print(f"\nTraining for {num_steps} steps...")
    model.train()
    for step in range(num_steps):
        features, targets, input_lengths, target_lengths = \
            generate_synthetic_speech_data(
                batch_size, max_time, feature_dim, max_label_len, vocab_size, device
            )

        log_probs = model(features)  # (batch, time, vocab)
        # CTC loss expects (time, batch, vocab)
        log_probs_t = log_probs.permute(1, 0, 2)

        loss = ctc_loss(log_probs_t, targets, input_lengths, target_lengths)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if (step + 1) % 50 == 0:
            print(f"  Step {step+1}/{num_steps} | CTC Loss: {loss.item():.4f}")

    # Decode some examples
    print("\nDecoding examples (greedy):")
    model.eval()
    with torch.no_grad():
        features, targets, input_lengths, target_lengths = \
            generate_synthetic_speech_data(
                4, max_time, feature_dim, max_label_len, vocab_size, device
            )
        log_probs = model(features)
        decoded = decoder.decode(log_probs)

        offset = 0
        for i in range(4):
            tlen = target_lengths[i].item()
            target_seq = targets[offset:offset+tlen].tolist()
            offset += tlen
            print(f"  Example {i+1}:")
            print(f"    Target:  {target_seq}")
            print(f"    Decoded: {decoded[i]}")

    # Beam search comparison
    print("\nBeam search decoding (beam_width=5):")
    beam_decoder = BeamSearchDecoder(blank_idx=0, beam_width=5)
    with torch.no_grad():
        beam_decoded = beam_decoder.decode(log_probs[:2])
        for i in range(2):
            print(f"  Example {i+1} beam: {beam_decoded[i]}")

    print("\nDone!")


if __name__ == "__main__":
    demo()
