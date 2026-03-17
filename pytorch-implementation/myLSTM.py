import torch
import torch.nn as nn
from collections import Counter
from torch.utils.data import Dataset
class Vocab:
    def __init__(self, texts, max_size=10000, min_freq=2):
        # 1. 简单的分词（按空格切分，去掉标点）
        word_counts = Counter()
        for text in texts:
            word_counts.update(text.lower().split())
        
        # 2. 预留特殊 Token
        # <pad>: 填充符号，<unk>: 未知词
        self.id_to_str = {0: "<pad>", 1: "<unk>"}
        self.str_to_id = {"<pad>": 0, "<unk>": 1}
        
        # 3. 选出高频词进入词典
        idx = 2
        for word, freq in word_counts.most_common(max_size):
            if freq >= min_freq:
                self.str_to_id[word] = idx
                self.id_to_str[idx] = word
                idx += 1
    
    def __len__(self):
        return len(self.id_to_str)

    def encode(self, text):
        """将文本转为数字列表"""
        return [self.str_to_id.get(word, self.str_to_id["<unk>"]) for word in text.lower().split()]

class IMDbDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=50):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 1. 文本转数字索引
        tokens = self.vocab.encode(self.texts[idx])
        
        # 2. 截断与补齐 (Padding)
        if len(tokens) < self.max_len:
            # 补 <PAD> (索引为0)
            tokens = tokens + [0] * (self.max_len - len(tokens))
        else:
            tokens = tokens[:self.max_len]
            
        return {
            "x": torch.tensor(tokens, dtype=torch.long),
            "y": torch.tensor(self.labels[idx], dtype=torch.long)
        }
    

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
        
        h : torch.Tensor = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=embeds.dtype)
        c : torch.Tensor = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=embeds.dtype)
        
        outputs = []
        for t in range(seq_len):
            x_t = embeds[:, t, :]
            h, c = self.cell(x_t, h, c)
            outputs.append(h.unsqueeze(1))
            
        out = self.fc(h)
        return out 