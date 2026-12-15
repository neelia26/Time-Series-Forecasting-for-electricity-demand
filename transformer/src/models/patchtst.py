"""PatchTST-style encoder (Nie et al., 2023), optional second variant.

Part B (model and training). Univariate: it uses the load channel only.
Instance normalisation per window, patches of 16 hours with stride 8
(512 hours -> 64 patches with end padding), a Transformer encoder, and a
flatten + linear head that outputs all 96 hours.
"""
import torch
from torch import nn


class PatchTST(nn.Module):
    def __init__(self, input_len: int = 512, horizon: int = 96, patch_len: int = 16, stride: int = 8,
                 d_model: int = 128, n_heads: int = 16, n_layers: int = 3, d_ff: int = 256,
                 dropout: float = 0.2):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (input_len - patch_len) // stride + 2           # +1 for end padding
        self.pad = nn.ReplicationPad1d((0, stride))
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.empty(1, self.n_patches, d_model).uniform_(-0.02, 0.02))
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(dropout),
                                  nn.Linear(self.n_patches * d_model, horizon))

    def forward(self, enc_x: torch.Tensor, dec_x: torch.Tensor = None) -> torch.Tensor:
        x = enc_x[..., 0]                                                  # (B, L) scaled load
        mu = x.mean(1, keepdim=True)
        sd = x.std(1, keepdim=True) + 1e-5
        x = (x - mu) / sd                                                  # instance norm (RevIN)
        x = self.pad(x.unsqueeze(1)).squeeze(1)
        patches = x.unfold(1, self.patch_len, self.stride)                 # (B, N, P)
        z = self.dropout(self.embed(patches) + self.pos)
        y = self.head(self.encoder(z))                                     # (B, H)
        return y * sd + mu
