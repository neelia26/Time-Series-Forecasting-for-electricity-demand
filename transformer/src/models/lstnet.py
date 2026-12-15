"""LSTNet (Lai et al., 2018), the 2017 CNN + RNN baseline in the model timeline.

Follows the authors' code (github.com/laiguokun/LSTNet, models/LSTNet.py) and
the defaults in its main.py / ele.sh: 100 conv filters of width 6, GRU of 100
units, skip-GRU of 5 units with skip 24 (the daily period), autoregressive
highway over the last 24 hours, dropout 0.2, linear output.

One change for our protocol: the original predicts a single value h hours
ahead. Here the final linear layer and the highway output all 96 hours at once
(direct multi-step), so LSTNet is scored on exactly the same 512 -> 96 test
windows as the Transformer and PatchTST. Univariate: it uses the load channel.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LSTNet(nn.Module):
    def __init__(self, input_len: int = 512, horizon: int = 96, hid_cnn: int = 100, hid_rnn: int = 100,
                 hid_skip: int = 5, cnn_kernel: int = 6, skip: int = 24, highway_window: int = 24,
                 dropout: float = 0.2):
        super().__init__()
        self.P, self.H = input_len, horizon
        self.hid_r, self.hid_c, self.hid_s = hid_rnn, hid_cnn, hid_skip
        self.skip, self.hw = skip, highway_window
        self.pt = (input_len - cnn_kernel) // skip if skip > 0 else 0       # number of skip periods

        self.conv1 = nn.Conv2d(1, hid_cnn, kernel_size=(cnn_kernel, 1))   # m = 1 series
        self.gru1 = nn.GRU(hid_cnn, hid_rnn)
        self.dropout = nn.Dropout(dropout)
        if skip > 0:
            self.gru_skip = nn.GRU(hid_cnn, hid_skip)
            self.linear1 = nn.Linear(hid_rnn + skip * hid_skip, horizon)
        else:
            self.linear1 = nn.Linear(hid_rnn, horizon)
        if highway_window > 0:
            self.highway = nn.Linear(highway_window, horizon)

    def forward(self, enc_x: torch.Tensor, dec_x: torch.Tensor = None) -> torch.Tensor:
        x = enc_x[..., :1]                                                  # (B, P, 1) scaled load
        b = x.size(0)

        # Convolution: short-term local patterns across time
        c = x.view(b, 1, self.P, 1)
        c = self.dropout(F.relu(self.conv1(c))).squeeze(3)                 # (B, hidC, P-k+1)

        # Recurrent: long-term dependencies over the whole window
        r = c.permute(2, 0, 1).contiguous()                                 # (T, B, hidC)
        _, r = self.gru1(r)
        r = self.dropout(r.squeeze(0))                                      # (B, hidR)

        # Recurrent-skip: links the same hour on consecutive days (period p = skip)
        if self.skip > 0:
            s = c[:, :, -self.pt * self.skip:].contiguous()
            s = s.view(b, self.hid_c, self.pt, self.skip)
            s = s.permute(2, 0, 3, 1).contiguous().view(self.pt, b * self.skip, self.hid_c)
            _, s = self.gru_skip(s)
            s = self.dropout(s.view(b, self.skip * self.hid_s))
            r = torch.cat((r, s), 1)

        res = self.linear1(r)                                               # (B, H)

        # Autoregressive highway: linear part that keeps the output on the input's scale
        if self.hw > 0:
            res = res + self.highway(x[:, -self.hw:, 0])
        return res
