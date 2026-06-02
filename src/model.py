from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models


def build_model(num_classes: int, model_name: str = "efficientnet_b0", pretrained: bool = True) -> nn.Module:
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def save_checkpoint(
    path: Path,
    model: nn.Module,
    class_names: list[str],
    *,
    model_name: str,
    image_size: int,
    metadata: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "image_size": image_size,
            "class_names": class_names,
            "model_state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device | str | None = None):
    device = torch.device(device or "cpu")
    checkpoint = torch.load(path, map_location=device)
    class_names = list(checkpoint["class_names"])
    model = build_model(num_classes=len(class_names), model_name=checkpoint.get("model_name", "efficientnet_b0"), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, checkpoint
