import torch
import torch.nn as nn
from collections import Counter

class Vocab:
    def __init__(self, texts, max_size=5000, min_freq=2):
        self.char_counts = Counter("".join(texts))
        # 只要频率高的前 max_size 个字
        self.idx_to_char = ['<PAD>', '<UNK>', '<SOS>', '<EOS>']
        for char, freq in self.char_counts.most_common(max_size):
            if freq >= min_freq:
                self.idx_to_char.append(char)
        
        self.char_to_idx = {ch: i for i, ch in enumerate(self.idx_to_char)}
        self.vocab_size = len(self.idx_to_char)

    def encode(self, text):
        return [self.char_to_idx.get(ch, self.char_to_idx['<UNK>']) for ch in text]

    def decode(self, indices):
        return "".join([self.idx_to_char[i] for i in indices])

class myLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)
    
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor):
        combined = torch.cat((x, h_prev), dim=1)
        gates_out: torch.Tensor = self.gates(combined)
        i_linear, f_linear, g_linear, o_linear = gates_out.chunk(4, dim=1)
        i = torch.sigmoid(i_linear)
        f = torch.sigmoid(f_linear)
        g = torch.tanh(g_linear)
        o = torch.sigmoid(o_linear)

        c_next = f * c_prev + g * i
        h_next = torch.tanh(c_next) * o
        return h_next, c_next
    

class myLSTM(nn.Module):

    def __init__(self, 
                vocab_size : int,
                embedding_dim: int, 
                hidden_size: int, 
                output_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.cell = myLSTMCell(embedding_dim, hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, 
                x: torch.Tensor):
        batch_size, seq_len = x.size()
        
        """
        $$(Batch \ Size, Sequence \ Length, Embedding \ Dimension)$$
        - Batch Size ($B$)：比如 16, 表示你一次处理 16 条评论。
        - Sequence Length ($L$)：比如 50, 表示每条评论补齐到了 50 个词。
        - Embedding Dimension ($D$)：比如 100, 表示每个词由 100 维的向量代表。
        """

        embeds = self.embedding(x)
        
        h : torch.Tensor = torch.zeros(batch_size, self.hidden_size)
        c : torch.Tensor = torch.zeros(batch_size, self.hidden_size)
        
        outputs = []
        for t in range(seq_len):
            x_t = embeds[:, t, :]
            h, c = self.cell(x_t, h, c)
            outputs.append(h.unsqueeze(1))
            
        out = self.fc(h)
        return out 