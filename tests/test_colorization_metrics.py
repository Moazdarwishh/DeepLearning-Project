import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from src.data.colorization import split_lab
from src.evaluation.metrics import colorization_metrics, colorization_per_image, ssim_per_image
from src.training.tasks import ColorizationTask


def test_identical_images_are_perfect():
    x = torch.rand(2, 3, 32, 32)
    mae, psnr, ssim = colorization_per_image(x, x).T
    assert torch.all(mae == 0) and torch.all(psnr == 100) and torch.allclose(ssim, torch.ones(2), atol=1e-5)


def test_known_mae_and_psnr():
    a, b = torch.zeros(1, 3, 16, 16), torch.full((1, 3, 16, 16), 0.1)
    mae, psnr, _ = colorization_per_image(a, b)[0]
    assert math.isclose(mae.item(), 25.5, rel_tol=1e-5)
    assert math.isclose(psnr.item(), 20.0, rel_tol=1e-4)


def test_ssim_drops_with_noise():
    x = torch.rand(1, 3, 32, 32)
    noisy = (x + 0.3 * torch.randn_like(x)).clamp(0, 1)
    assert ssim_per_image(noisy, x).item() < 0.9


def test_metrics_average_per_image_rows():
    rows = torch.tensor([[10.0, 20.0, 0.5], [30.0, 40.0, 0.7]])
    assert colorization_metrics(rows) == pytest.approx({"mae": 20.0, "psnr": 30.0, "ssim": 0.6})


class _PerfectColorizer(nn.Module):
    def __init__(self, ab):
        super().__init__()
        self.ab = ab
        self.dummy = nn.Parameter(torch.zeros(()))

    def forward(self, L):
        return self.ab + 0 * self.dummy


def test_task_returns_loss_and_per_image_metrics():
    L, ab = split_lab(torch.rand(4, 3, 32, 32))
    loss, per_image, targets = ColorizationTask().forward(_PerfectColorizer(ab), (L, ab), "cpu")
    assert loss.item() < 1e-6 and per_image.shape == (4, 3) and targets.shape == (4,)
    assert ColorizationTask().metrics(per_image, targets)["psnr"] > 60
