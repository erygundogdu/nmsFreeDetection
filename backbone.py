import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights


class Backbone(nn.Module):
    def __init__(self, pretrained=True, include_p2=False):
        super().__init__()

        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = convnext_tiny(weights=weights)

        self.stage1 = model.features[:2]
        self.stage2 = model.features[2:4]
        self.stage3 = model.features[4:6]
        self.stage4 = model.features[6:8]

        self.include_p2 = include_p2
        self.out_channels = (96, 192, 384, 768) if include_p2 else (192, 384, 768)
        self.strides = (4, 8, 16, 32) if include_p2 else (8, 16, 32)

    def forward(self, x):
        p2 = self.stage1(x)
        p3 = self.stage2(p2)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)

        return (p2, p3, p4, p5) if self.include_p2 else (p3, p4, p5)
