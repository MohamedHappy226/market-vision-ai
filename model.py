"""Model definition for the supermarket product classifier.

The backbone is MobileNetV3-Small pretrained on ImageNet. Training the whole
network from scratch on ~2.6k photos would overfit badly and take hours on CPU,
so we reuse the pretrained features and train a new classifier head on top.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

IMAGE_SIZE = 224


class ProductClassifier(nn.Module):
    """MobileNetV3-Small backbone with two heads.

    The dataset labels every photo twice: a fine-grained product
    ("Granny-Smith") and a coarser product type ("Apple"). Predicting both from
    a shared backbone costs almost nothing and makes the output far more useful
    — if the fine head is unsure between two apple varieties, the coarse head
    can still say "this is an apple" with confidence.
    """

    def __init__(self, num_fine: int, num_coarse: int, pretrained: bool = True):
        super().__init__()

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool

        in_features = backbone.classifier[0].in_features  # 576
        hidden = 512

        self.shared = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.3),
        )

        self.fine_head = nn.Linear(hidden, num_fine)
        self.coarse_head = nn.Linear(hidden, num_coarse)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.shared(x)
        return self.fine_head(x), self.coarse_head(x)

    def freeze_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, count: int = 4) -> None:
        """Unfreeze the deepest `count` feature blocks for fine-tuning.

        The early blocks detect edges and colour blobs that transfer fine from
        ImageNet; the late blocks are the ones that need to learn what a carton
        of oat milk looks like.
        """
        for block in list(self.features)[-count:]:
            for param in block.parameters():
                param.requires_grad = True


def build_transforms(train: bool):
    from torchvision import transforms

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize(int(IMAGE_SIZE * 1.14)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            normalize,
        ]
    )
