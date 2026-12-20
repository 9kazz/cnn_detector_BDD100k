from math import prod

import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet, ResNet18_Weights

class DetectionCNN(nn.Module):
    """Map a batch of images to [B, H, W, n_anchors, n_params]."""
    def __init__(self, n_anchors: int, n_classes: int):
        super().__init__()
        self.backbone = Backbone()
        self.head     = Head(self.backbone.out_channels, n_anchors, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.head(x)
        return x

    def get_backbone_params(self):
        return self.backbone.parameters()    
    def get_backbone_train_params(self):
        return self.backbone.trainable.parameters()
    
    def get_head_params(self):
        return self.head.parametrs()
    def get_head_train_params(self):
        return self.head.parameters()


class Backbone(nn.Module):
    '''Extract feature map from original image.'''

    model:     ResNet
    frozen:    nn.Sequential
    trainable: nn.Sequential

    out_channels:  int = 256 # default parameters for resnet18
    output_stride: int = 16

    def __init__(self):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        self.frozen = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool,
                resnet.layer1,
                resnet.layer2,
        )
        
        self.trainable = resnet.layer3

        self.frozen.requires_grad_(False)
        self.frozen.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frozen(x)
        x = self.trainable(x)
        return x
    
class Head(nn.Module):
    """Predict [H, W, n_anchors, n_params] via feature map."""

    in_channels:     int
    n_anchors:       int
    n_predictable:   int
    predict_anchors: nn.Conv2d

    def __init__(self, 
                 in_channels: int,
                 n_anchors:   int, 
                 n_classes:   int):
        super().__init__()
        self.n_anchors   = n_anchors
        self.in_channels = in_channels
        self.n_predictable   = 5 + n_classes # [dx, dy, dw, dh, objectness, class1, ..., classN]
        self.predict_anchors = nn.Conv2d(self.in_channels, n_anchors * self.n_predictable, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred = self.predict_anchors(x)
        return pred.permute(0, 2, 3, 1).unflatten(-1, (self.n_anchors, self.n_predictable))
