"""ResNet-18 pyramid with a pre-activation P3 tap for distillation."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Backbone(nn.Module):
    out_channels = (128, 256, 512)
    strides = (8, 16, 32)
    initial_weights = "torchvision.ResNet18_Weights.IMAGENET1K_V1"

    def __init__(self, pretrained=True, weights_path=None):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained and weights_path is None else None
        net = resnet18(weights=weights)
        if weights_path is not None:
            net.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        self.conv1, self.bn1 = net.conv1, net.bn1
        self.relu = nn.LeakyReLU(0.1, inplace=True)
        self.maxpool = net.maxpool
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                block.relu = nn.LeakyReLU(0.1, inplace=True)
        # The last layer2 block reuses its activation twice. Keep its residual
        # sum intact for the loss while passing the activated tensor downstream.
        self.layer2[-1].relu = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x, *, return_pre_activation=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2[0](x)
        block = self.layer2[1]  # ResNet-18: identity shortcut, stride 1
        residual = block.relu(block.bn1(block.conv1(x)))
        pre_p3 = x + block.bn2(block.conv2(residual))
        p3 = block.relu(pre_p3)
        p4 = self.layer3(p3)
        p5 = self.layer4(p4)
        pyramid = (p3, p4, p5)
        if return_pre_activation:
            return pre_p3, pyramid
        return pyramid
