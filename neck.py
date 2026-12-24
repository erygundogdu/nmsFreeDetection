import torch
import torch.nn as nn
import torch.nn.functional as F


class TopDownFusion(nn.Module):
    """Fuse an adjacent coarse level into a lateral feature at its native size."""

    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=False)
        self.spatial = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        # Start with lateral + 0.5 * upsampled, then learn the channel mix.
        with torch.no_grad():
            nn.init.dirac_(self.mix.weight[:, :channels])
            nn.init.dirac_(self.mix.weight[:, channels:])
            self.mix.weight[:, channels:].mul_(0.5)
            nn.init.zeros_(self.spatial.weight)

    def forward(self, lateral, coarse):
        up = F.interpolate(coarse, size=lateral.shape[-2:], mode="nearest")
        fused = self.mix(torch.cat((lateral, up), dim=1))
        return fused + self.spatial(fused)


class FPN(nn.Module):
    """Top down from P5 to P3 or P2. Inputs and outputs are fine to coarse."""

    def __init__(self, in_channels=(96, 192, 384, 768), channels=128):
        super().__init__()
        count = len(in_channels)
        if count not in (3, 4):
            raise ValueError("Expected P3-P5 or P2-P5 backbone features.")
        self.strides = (4, 8, 16, 32)[-count:]
        self.out_channels = (channels,) * count
        self.lateral = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            for c in in_channels
        )
        self.fuse = nn.ModuleList(TopDownFusion(channels) for _ in range(count - 1))

    def forward(self, features):
        levels = [proj(x) for proj, x in zip(self.lateral, features, strict=True)]
        for i in reversed(range(len(self.fuse))):
            levels[i] = self.fuse[i](levels[i], levels[i + 1])
        return tuple(levels)
