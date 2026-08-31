from __future__ import annotations

import torch
import torch.nn as nn


def _groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2):
        if channels % g == 0:
            return g
    return 1


class SepConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False),
            nn.GroupNorm(_groups(in_ch), in_ch),
            nn.GELU(),
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.skip = None
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_groups(out_ch), out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.skip is not None:
            x = self.skip(x)
        return x + y


class TinyECGDSCNN(nn.Module):
    """Lightweight depthwise-separable 1D CNN student for raw 12-lead ECG.

    Input:  [B, 12, T]
    Output: logits [B, C], embedding [B, D]
    """

    def __init__(self, num_classes: int, model_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.num_classes = int(num_classes)
        self.model_dim = int(model_dim)
        self.encoder = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.GroupNorm(_groups(32), 32),
            nn.GELU(),
            SepConvBlock(32, 64, kernel_size=15, stride=2, dropout=dropout),
            SepConvBlock(64, 96, kernel_size=9, stride=2, dropout=dropout),
            SepConvBlock(96, 128, kernel_size=7, stride=2, dropout=dropout),
            SepConvBlock(128, 128, kernel_size=7, stride=1, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projector = nn.Sequential(
            nn.Linear(128, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.classifier = nn.Linear(model_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"x must be [B,12,T], got {tuple(x.shape)}")
        h = self.encoder(x.float())
        q = self.pool(h).squeeze(-1)
        return self.projector(q)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        emb = self.encode(x)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb
        return logits
