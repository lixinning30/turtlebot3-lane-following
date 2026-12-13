"""Official torchvision DeepLabV3 with a three-class output head."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)

from . import CLASS_NAMES


def build_model(pretrained=True):
    # Explicit weights_backbone=None prevents accidental downloads for inference/tests.
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    if pretrained:
        cache = Path(os.environ.get("TORCH_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "torch")))
        torch.hub.set_dir(str(cache / "hub"))
    model = deeplabv3_mobilenet_v3_large(weights=weights, weights_backbone=None, aux_loss=True)
    model.classifier[-1] = nn.Conv2d(model.classifier[-1].in_channels, len(CLASS_NAMES), 1)
    model.aux_classifier[-1] = nn.Conv2d(model.aux_classifier[-1].in_channels, len(CLASS_NAMES), 1)
    return model


def freeze_batch_norm(model):
    """Retain pretrained running statistics, including ASPP's pooled 1x1 branch.

    This also permits batch size 1 and the last partial batch. Affine parameters
    remain trainable. Call after each model.train().
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def choose_device(requested="auto"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this Python environment")
    return device


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("classes") != list(CLASS_NAMES):
        raise ValueError("Checkpoint classes do not match background/yellow_line/white_line")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
