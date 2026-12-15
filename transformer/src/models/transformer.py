"""Encoder-decoder Transformer for load forecasting.

Part B (model and training). Follows Vaswani et al. (2017) with the
load-forecasting changes of L'Heureux et al. (2022) (calendar inputs and an
input projection) and the direct "generative" decoder of Informer
(Zhou et al., 2021) as implemented by Hertel et al. (2022): the decoder gets
the last K known hours plus H placeholders (load = 0, real calendar) and
returns all H forecasts in one forward pass.
"""
import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal position signal added to every token (no parameters)."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class LoadTransformer(nn.Module):
    def __init__(self, n_features: int = 9, horizon: int = 96, d_model: int = 64, n_heads: int = 4,
                 n_enc: int = 2, n_dec: int = 2, d_ff: int = 128, dropout: float = 0.1,
                 norm_first: bool = False):
        super().__init__()
        self.horizon = horizon
        self.enc_proj = nn.Linear(n_features, d_model)       # "N-space transformation"
        self.dec_proj = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=n_heads, num_encoder_layers=n_enc, num_decoder_layers=n_dec,
            dim_feedforward=d_ff, dropout=dropout, batch_first=True, norm_first=norm_first)
        self.head = nn.Linear(d_model, 1)

    def forward(self, enc_x: torch.Tensor, dec_x: torch.Tensor) -> torch.Tensor:
        src = self.dropout(self.pos(self.enc_proj(enc_x)))                # (B, L, d)
        tgt = self.dropout(self.pos(self.dec_proj(dec_x)))                # (B, K+H, d)
        mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1), device=tgt.device)
        out = self.transformer(src, tgt, tgt_mask=mask, tgt_is_causal=True)
        return self.head(out[:, -self.horizon:]).squeeze(-1)             # (B, H)
