"""The two models we compare.

Model A  "SimpleCNN": a CNN trained from scratch.  Same building blocks as the
         Fashion-MNIST demo CNN from class (Conv -> ReLU -> MaxPool, then
         Dropout + Linear), scaled up to 3-channel 128x128 leaf photos and
         with BatchNorm + global average pooling to keep the parameter count small.

Model B  "ResNet18": ImageNet-pretrained ResNet-18 (He et al., 2016; torchvision
         weights) fine-tuned end to end with a new 4-way output layer.
"""
import torch.nn as nn
from torchvision import models

from common import NUM_CLASSES


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),   # "same" padding
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),                                     # spatial size halves
    )


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 32  x 64 x 64
            conv_block(32, 64),    # 64  x 32 x 32
            conv_block(64, 128),   # 128 x 16 x 16
            conv_block(128, 256),  # 256 x  8 x  8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)    # 256 x 1 x 1
        self.classifier = nn.Sequential(
            nn.Flatten(),                      # 256
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),       # logits, no softmax (CrossEntropyLoss)
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def resnet18_finetune(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)   # replace 1000-way ImageNet head
    return m


# per-model settings used by train.py / evaluate.py
CONFIGS = {
    "cnn": dict(build=SimpleCNN, img_size=128, norm="train", epochs=30, lr=1e-3,
                weight_decay=1e-4, batch_size=32),
    "resnet18": dict(build=resnet18_finetune, img_size=224, norm="imagenet", epochs=12,
                     lr=1e-4, weight_decay=1e-4, batch_size=32),
}


def count_params(model):
    return sum(p.numel() for p in model.parameters())
