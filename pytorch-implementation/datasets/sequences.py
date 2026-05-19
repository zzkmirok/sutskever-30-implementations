"""
Synthetic dataset generators for sequence-based tasks.

Provides ready-to-use PyTorch Datasets for training demos without external data.
Each generator produces deterministic data given a seed for reproducibility.
"""
import torch
from torch.utils.data import Dataset


class CopyTaskDataset(Dataset):
    """
    Sequence copy task: model must learn to reproduce the input sequence.

    Input: [SOS] + random_tokens + [EOS]
    Target: random_tokens + [EOS] + [PAD...]

    This tests whether a seq2seq model can learn the identity mapping.

    Args:
        num_samples: Number of sequences to generate.
        seq_len: Length of each random token sequence.
        vocab_size: Number of possible token values (excluding special tokens).
        seed: Random seed for reproducibility.
    """

    # Special token IDs
    PAD = 0
    SOS = 1
    EOS = 2

    def __init__(self, num_samples: int = 1000, seq_len: int = 10,
                 vocab_size: int = 8, seed: int = 42):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.special_tokens = 3  # PAD, SOS, EOS

        rng = torch.Generator().manual_seed(seed)
        # Random tokens in range [3, 3+vocab_size)
        self.data = torch.randint(
            self.special_tokens,
            self.special_tokens + vocab_size,
            (num_samples, seq_len),
            generator=rng,
        )

    @property
    def total_vocab_size(self) -> int:
        """Total vocabulary including special tokens."""
        return self.vocab_size + self.special_tokens

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            src: (seq_len + 1,) tensor — [SOS] + tokens
            tgt: (seq_len + 1,) tensor — tokens + [EOS]
        """
        tokens = self.data[idx]
        src = torch.cat([torch.tensor([self.SOS]), tokens])
        tgt = torch.cat([tokens, torch.tensor([self.EOS])])
        return src, tgt


class NextTokenDataset(Dataset):
    """
    Next-token prediction task for language modeling.

    Generates random token sequences where input is seq[:-1] and target is seq[1:].
    Simulates a simple language modeling setup.

    Args:
        num_samples: Number of sequences to generate.
        seq_len: Length of each sequence (model sees seq_len-1 tokens, predicts next).
        vocab_size: Number of possible token values.
        seed: Random seed for reproducibility.
    """

    PAD = 0

    def __init__(self, num_samples: int = 5000, seq_len: int = 32,
                 vocab_size: int = 50, seed: int = 42):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        rng = torch.Generator().manual_seed(seed)
        # Tokens in range [1, vocab_size+1) — reserve 0 for PAD
        self.data = torch.randint(1, vocab_size + 1, (num_samples, seq_len), generator=rng)

    @property
    def total_vocab_size(self) -> int:
        """Total vocabulary including PAD token."""
        return self.vocab_size + 1

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            inputs: (seq_len - 1,) tensor — all tokens except last
            targets: (seq_len - 1,) tensor — all tokens except first (shifted by 1)
        """
        seq = self.data[idx]
        return seq[:-1], seq[1:]


class SortingDataset(Dataset):
    """
    Sequence sorting task: model must learn to sort input tokens.

    Input: random permutation of tokens
    Target: sorted version of those tokens

    Tests whether a model can learn ordering relationships.

    Args:
        num_samples: Number of sequences.
        seq_len: Length of each sequence.
        vocab_size: Range of values to sort.
        seed: Random seed.
    """

    def __init__(self, num_samples: int = 1000, seq_len: int = 10,
                 vocab_size: int = 10, seed: int = 42):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        rng = torch.Generator().manual_seed(seed)
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len), generator=rng)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            inputs: (seq_len,) unsorted tokens
            targets: (seq_len,) sorted tokens
        """
        unsorted = self.data[idx]
        sorted_seq, _ = torch.sort(unsorted)
        return unsorted, sorted_seq
