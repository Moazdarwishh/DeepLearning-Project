from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.colorization import merge_lab

from .base import Encoder


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNetDecoder(nn.Module):
    """Upsamples the deepest feature map back to full size, joining each shallower encoder stage on the way."""

    def __init__(self, encoder_channels: list[int], widths=(256, 128, 64, 32, 32)):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        w3, w2, w1, w_half, w_full = widths
        self.bottleneck = nn.Sequential(nn.Conv2d(c4, w3, 1, bias=False), nn.BatchNorm2d(w3), nn.ReLU(inplace=True))
        self.up3 = conv_block(w3 + c3, w3)
        self.up2 = conv_block(w3 + c2, w2)
        self.up1 = conv_block(w2 + c1, w1)
        self.up_half = conv_block(w1, w_half)
        self.up_full = conv_block(w_half + 1, w_full)
        self.out = nn.Conv2d(w_full, 2, 1)

    @staticmethod
    def _up(x: torch.Tensor, size) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, features: list[torch.Tensor], L: torch.Tensor) -> torch.Tensor:
        f1, f2, f3, f4 = features
        x = self.bottleneck(f4)
        x = self.up3(torch.cat([self._up(x, f3.shape[-2:]), f3], dim=1))
        x = self.up2(torch.cat([self._up(x, f2.shape[-2:]), f2], dim=1))
        x = self.up1(torch.cat([self._up(x, f1.shape[-2:]), f1], dim=1))
        x = self.up_half(self._up(x, (L.shape[-2] // 2, L.shape[-1] // 2)))
        x = self.up_full(torch.cat([self._up(x, L.shape[-2:]), L], dim=1))
        return torch.tanh(self.out(x))


class ColorizationUNet(nn.Module):
    """Grayscale L channel in, predicted ab colour channels out (both scaled to -1..1)."""

    def __init__(self, encoder: Encoder, norm_mean, norm_std):
        super().__init__()
        self.encoder = encoder
        self.decoder = UNetDecoder(encoder.out_channels)
        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("norm_std", torch.tensor(norm_std, dtype=torch.float32).view(1, 3, 1, 1))

    def encoder_input(self, L: torch.Tensor) -> torch.Tensor:
        """The grayscale photo as the RGB image the encoder was trained on, normalised the same way."""
        gray = merge_lab(L, torch.zeros_like(L).expand(-1, 2, -1, -1))
        return (gray - self.norm_mean) / self.norm_std

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder.forward_features(self.encoder_input(L)), L)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self.encoder, "frozen", False):
            self.encoder.eval()
        return self
