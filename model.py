"""Model: a CNN followed by a hash layer.

    image -> CNN (ResNet-18) -> 512 features -> hash layer -> K values
                                                  training: tanh -> values in ]-1, 1[
                                                  search:   sign -> bits 0 / 1
"""

import torch
import torch.nn as nn
from torchvision import models


class DeepHash(nn.Module):
    def __init__(self, bits=64):
        super().__init__()
        self.cnn = models.resnet18(weights="IMAGENET1K_V1")  # pretrained on ImageNet
        self.cnn.fc = nn.Identity()                          # remove the classification layer
        self.hash_layer = nn.Linear(512, bits)               # one output per bit

    def forward(self, images):
        """Training: tanh is smooth, so the network can learn by backpropagation."""
        return torch.tanh(self.hash_layer(self.cnn(images)))

    @torch.no_grad()
    def encode(self, images):
        """Search: sign, positive -> 1, negative -> 0. Also returns the CNN features."""
        features = self.cnn(images)
        bits = (self.hash_layer(features) > 0).to(torch.uint8)
        return bits, features
