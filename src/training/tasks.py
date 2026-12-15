from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Task(ABC):
    @abstractmethod
    def forward(self, model: nn.Module, batch, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (loss, outputs, targets) for one batch."""

    @abstractmethod
    def metrics(self, outputs: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
        """Metrics over a whole epoch (outputs/targets concatenated on CPU)."""


class ClassificationTask(Task):
    def __init__(self, num_classes: int, label_smoothing: float = 0.0):
        self.num_classes = num_classes
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, model, batch, device):
        images, labels = batch
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        return self.criterion(logits, labels), logits, labels

    def metrics(self, outputs, targets):
        from src.evaluation.metrics import classification_metrics
        return classification_metrics(outputs, targets, self.num_classes)


class ColorizationTask(Task):
    """L1 loss on the predicted ab channels; metrics on the rebuilt RGB image.

    Returns per-image metrics instead of whole images, so an epoch never holds every predicted image in memory.
    """

    def __init__(self):
        self.criterion = nn.L1Loss()

    def forward(self, model, batch, device):
        from src.data.colorization import merge_lab
        from src.evaluation.metrics import colorization_per_image

        L, ab = batch
        L, ab = L.to(device, non_blocking=True), ab.to(device, non_blocking=True)
        pred = model(L)
        loss = self.criterion(pred.float(), ab)
        with torch.no_grad():
            per_image = colorization_per_image(merge_lab(L, pred.float()), merge_lab(L, ab))
        return loss, per_image, per_image[:, 0]

    def metrics(self, outputs, targets):
        from src.evaluation.metrics import colorization_metrics
        return colorization_metrics(outputs)
