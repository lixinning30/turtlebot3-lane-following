"""Loss and validation shared by training and held-out evaluation."""
import torch
from torch import nn
from torch.nn import functional as F

from .metrics import SegmentationMetrics


class LaneLoss(nn.Module):
    def __init__(self, weights=(1.0, 4.0, 4.0), dice_weight=0.5):
        super().__init__()
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        valid = target != 255
        if not valid.any():
            return logits.sum() * 0
        ce = F.cross_entropy(logits, target, weight=self.weights, ignore_index=255)
        safe_target = target.masked_fill(~valid, 0)
        encoded = F.one_hot(safe_target, 3).permute(0, 3, 1, 2).float()
        probability = logits.softmax(1) * valid.unsqueeze(1)
        encoded = encoded * valid.unsqueeze(1)
        intersection = (probability * encoded).sum((0, 2, 3))
        total = (probability + encoded).sum((0, 2, 3))
        dice = (2 * intersection + 1e-6) / (total + 1e-6)
        return ce + self.dice_weight * (1 - dice[1:].mean())


@torch.inference_mode()
def validate(model, loader, device, criterion=None):
    model.eval()
    metrics = SegmentationMetrics()
    total_loss = 0.0
    for images, target in loader:
        images, target = images.to(device), target.to(device)
        logits = model(images)["out"]
        metrics.update(logits.argmax(1), target)
        if criterion is not None:
            total_loss += float(criterion(logits, target)) * images.shape[0]
    result = metrics.compute()
    if criterion is not None:
        result["loss"] = total_loss / len(loader.dataset)
    return result
