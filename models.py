import torch
import torch.nn as nn
from features import n_features
from dataset import n_classes

# deep models for train.py. both take [B, T, n_features] windows and return [B, n_classes] logits
# (logreg and lightgbm live in train.py, theyre just sklearn calls)

class Standardize(nn.Module):
    # per-feature mean/std from the training windows. kept as buffers so theyre saved in the checkpoint and live.py normalizes the same way
    def __init__(self, n=n_features):
        super().__init__()
        self.register_buffer('mu', torch.zeros(n))
        self.register_buffer('sd', torch.ones(n))

    def forward(self, x):
        return (x - self.mu) / self.sd

class TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        pad = dilation * (kernel - 1) // 2 # same length out as in. not causal, the whole window is already there when we classify it
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)

class TCN(nn.Module):
    def __init__(self, hidden=64, kernel=3, levels=4, dropout=0.2):
        super().__init__()
        # dilations 1, 2, 4, 8 with two kernel-3 convs each -> receptive field 1 + 2*2*15 = 61 frames, about the whole 64 frame window
        self.norm = Standardize()
        self.blocks = nn.Sequential(*[TCNBlock(n_features if i == 0 else hidden, hidden, kernel, 2**i, dropout) for i in range(levels)])
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = self.blocks(self.norm(x).transpose(1, 2)) # conv1d wants [B, channels, T]
        return self.head(x.mean(-1)) # average over time

class GRU(nn.Module):
    def __init__(self, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.norm = Standardize()
        self.gru = nn.GRU(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        out, _ = self.gru(self.norm(x))
        return self.head(out[:, -1]) # last hidden state has seen the whole window

models = {'tcn': TCN, 'gru': GRU}
