import torch
import torch.nn as nn


class Backbone(nn.Module):
    def __init__(self, in_channels, num_classes, patch_size=13):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(self._infer_flattened_dim(), 512),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(512, num_classes)

    def _infer_flattened_dim(self):
        with torch.no_grad():
            x = torch.zeros(1, self.in_channels, self.patch_size, self.patch_size)
            return self.encoder(x).flatten(1).shape[1]

    def forward(self, x):
        feature = self.encoder(x).flatten(1)
        feature = self.fc(feature)
        return self.classifier(feature)
