"""Small three-scale encoder-decoder for pixel-wise binary logits."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class TinySegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode_full = conv_block(3, 8)
        self.encode_half = conv_block(8, 16)
        self.bottleneck = conv_block(16, 24)
        self.decode_half = conv_block(24 + 16, 16)
        self.decode_full = conv_block(16 + 8, 8)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, images):
        full = self.encode_full(images)
        half = self.encode_half(self.pool(full))
        low = self.bottleneck(self.pool(half))
        up_half = F.interpolate(low, size=half.shape[-2:], mode="bilinear", align_corners=False)
        half = self.decode_half(torch.cat((up_half, half), dim=1))
        up_full = F.interpolate(half, size=full.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decode_full(torch.cat((up_full, full), dim=1)))
