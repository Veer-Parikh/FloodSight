"""U-Net decoder with a TorchVision ResNet-18 encoder through layer 3."""

import torch
from torch import nn
from torchvision.models import resnet18

from floodsight.models.unet import DecoderBlock, block, pad_to


class ResNetUNet(nn.Module):
    def __init__(self, in_channels, rgb_indices, weights=None):
        super().__init__()
        backbone = resnet18(weights=None)
        if weights is not None:
            backbone.load_state_dict(weights)
        self.adapter = nn.Conv2d(in_channels, 3, 1, bias=False)
        with torch.no_grad():
            self.adapter.weight.zero_()
            for output, source in enumerate(rgb_indices):
                self.adapter.weight[output, source] = 1
        self.full = block(in_channels, 8)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.quarter = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.eighth = backbone.layer2
        self.center = backbone.layer3
        self.decode_eighth = DecoderBlock(256, 128, 32)
        self.decode_quarter = DecoderBlock(32, 64, 24)
        self.decode_half = DecoderBlock(24, 64, 16)
        self.decode_full = DecoderBlock(16, 8, 8)
        self.head = nn.Conv2d(8, 3, 1)

    def forward(self, inputs):
        height, width = inputs.shape[-2:]
        padded = pad_to(inputs, 16)
        full = self.full(padded)
        half = self.stem(self.adapter(padded))
        quarter = self.quarter(half)
        eighth = self.eighth(quarter)
        x = self.decode_eighth(self.center(eighth), eighth)
        x = self.decode_quarter(x, quarter)
        x = self.decode_half(x, half)
        return self.head(self.decode_full(x, full))[..., :height, :width]
