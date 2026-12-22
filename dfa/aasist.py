"""Notebook 08's AASIST architecture, preserving the state dict keys."""

import torch
from torch import nn
from torch.nn import functional as F


class SincConv(nn.Module):
    def __init__(self, out_channels: int, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(
            1, out_channels, (kernel_size, 1), padding=(kernel_size // 2, 0), bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return F.selu(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )

    def forward(self, x):
        out = F.selu(self.bn1(self.conv1(x)))
        return F.selu(self.bn2(self.conv2(out)) + self.skip(x))


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ELU()

    def forward(self, nodes):
        projected = self.W(nodes)
        count = projected.shape[1]
        src = projected.unsqueeze(2).expand(-1, -1, count, -1)
        dst = projected.unsqueeze(1).expand(-1, count, -1, -1)
        energy = self.a(torch.cat([src, dst], dim=-1)).squeeze(-1)
        attention = self.drop(torch.softmax(energy, dim=-1))
        return self.act(torch.bmm(attention, projected))


class AASIST(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        base_channels: int = 32,
        gat_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.front_end = SincConv(base_channels)
        self.encoder = nn.Sequential(
            ResBlock(base_channels, base_channels * 2, stride=2),
            ResBlock(base_channels * 2, base_channels * 2),
            ResBlock(base_channels * 2, base_channels * 4, stride=2),
            ResBlock(base_channels * 4, base_channels * 4),
        )
        enc_ch = base_channels * 4
        self.t_pool = nn.AdaptiveAvgPool2d((None, 32))
        self.spec_proj = nn.Linear(enc_ch * 32, gat_dim)
        self.temp_proj = nn.Linear(enc_ch * (n_mels // 4), gat_dim)
        self.gat1 = GraphAttentionLayer(gat_dim, gat_dim, dropout)
        self.gat2 = GraphAttentionLayer(gat_dim, gat_dim, dropout)
        self.st_norm = nn.LayerNorm(gat_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(gat_dim, gat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gat_dim // 2, num_classes),
        )

    def forward(self, x):
        x = self.t_pool(self.encoder(self.front_end(x)))
        batch, channels, bands, frames = x.shape
        spectral = x.permute(0, 2, 1, 3).reshape(batch, bands, channels * frames)
        temporal = x.permute(0, 3, 1, 2).reshape(batch, frames, channels * bands)
        spectral = self.gat1(self.spec_proj(spectral)).mean(dim=1)
        temporal = self.gat2(self.temp_proj(temporal)).mean(dim=1)
        return self.fc(self.drop(self.st_norm(spectral + temporal)))
