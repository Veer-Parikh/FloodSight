"""Small PyTorch U-Net for CPU segmentation experiments."""

import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(1, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(1, out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.merge = block(out_channels + skip_channels, out_channels)

    def forward(self, inputs, skip):
        return self.merge(torch.cat((self.up(inputs), skip), dim=1))


def pad_to(inputs, multiple):
    height, width = inputs.shape[-2:]
    return F.pad(inputs, (0, -width % multiple, 0, -height % multiple))


class UNet(nn.Module):
    def __init__(self, in_channels: int, classes: int = 3, width: int = 8, *, skip_connections: bool = True):
        super().__init__()
        self.skip_connections = skip_connections
        self.encoder_one = block(in_channels, width)
        self.encoder_two = block(width, width * 2)
        self.bottleneck = block(width * 2, width * 4)
        self.pool = nn.MaxPool2d(2)
        self.decode_two = DecoderBlock(width * 4, width * 2 if skip_connections else 0, width * 2)
        self.decode_one = DecoderBlock(width * 2, width if skip_connections else 0, width)
        self.head = nn.Conv2d(width, classes, 1)

    def forward(self, inputs):
        height, width = inputs.shape[-2:]
        high = self.encoder_one(pad_to(inputs, 4))
        low = self.encoder_two(self.pool(high))
        center = self.bottleneck(self.pool(low))
        low_skip, high_skip = (low, high) if self.skip_connections else (low[:, :0], high[:, :0])
        output = self.decode_one(self.decode_two(center, low_skip), high_skip)
        return self.head(output)[..., :height, :width]
