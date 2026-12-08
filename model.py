import torch.nn as nn
from backbone import Backbone
from head import MultiScaleDetectHead


class Detector(nn.Module):
    def __init__(self, nc, hidden=128, pretrained=True):
        super().__init__()

        self.backbone = Backbone(pretrained)

        self.head = MultiScaleDetectHead(
            self.backbone.out_channels,
            hidden,
            nc,
            self.backbone.strides
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)