import torch.nn as nn
from backbone import Backbone
from head import MultiScaleDetectHead
from neck import FPN


class Detector(nn.Module):
    def __init__(self, nc, hidden=128, pretrained=True, use_fpn=True):
        super().__init__()

        self.backbone = Backbone(pretrained, include_p2=use_fpn)
        self.neck = FPN(self.backbone.out_channels, hidden) if use_fpn else nn.Identity()
        pyramid = self.neck if use_fpn else self.backbone

        self.head = MultiScaleDetectHead(
            pyramid.out_channels,
            hidden,
            nc,
            pyramid.strides
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(self.neck(features))
