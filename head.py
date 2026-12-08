import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from decoder import decode_multiscale


class DetectHead(nn.Module):
    
    def __init__(self,in_ch,hidden,nc,stride):
        super().__init__()
        self.out = nc +4 
        self.conv = nn.Sequential(nn.Conv2d(in_ch, hidden,1,1),nn.BatchNorm2d(hidden),nn.LeakyReLU(0.1),
        nn.Conv2d(hidden, hidden,3,1,padding=1),nn.BatchNorm2d(hidden),nn.LeakyReLU(0.1),
        nn.Conv2d(hidden, self.out,1,1))
        self.s = stride
    def forward(self,x):
        return self.conv(x)
    
class MultiScaleDetectHead(nn.Module):
    def __init__(self, in_channels, hidden, nc, strides=(8, 16, 32)):
        super().__init__()

        self.strides = strides

        self.heads = nn.ModuleList([
            DetectHead(in_ch, hidden, nc, stride)
            for in_ch, stride in zip(in_channels, strides)
        ])

    def forward(self, features):
        return tuple(
            head(x) for head, x in zip(self.heads, features)
        )
