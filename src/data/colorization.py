from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .classification import load_exclusions
from .datasets import load_cub
from .splits import load_split

_WHITE = (0.95047, 1.0, 1.08883)
_RGB_TO_XYZ = ((0.412453, 0.357580, 0.180423),
               (0.212671, 0.715160, 0.072169),
               (0.019334, 0.119193, 0.950227))
_DELTA = 6 / 29
L_SCALE, AB_SCALE = 50.0, 110.0


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1] (channels first, ...x3xHxW) to CIE Lab (L in 0..100, a/b roughly -110..110)."""
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = torch.tensor(_RGB_TO_XYZ, dtype=rgb.dtype, device=rgb.device)
    xyz = torch.einsum("ij,...jhw->...ihw", m, lin)
    white = torch.tensor(_WHITE, dtype=rgb.dtype, device=rgb.device).view(3, 1, 1)
    t = xyz / white
    f = torch.where(t > _DELTA ** 3, t.clamp(min=1e-12) ** (1 / 3), t / (3 * _DELTA ** 2) + 4 / 29)
    fx, fy, fz = f.unbind(-3)
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`rgb_to_lab`; the result is clipped to [0, 1]."""
    L, a, b = lab.unbind(-3)
    fy = (L + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], dim=-3)
    t = torch.where(f > _DELTA, f ** 3, 3 * _DELTA ** 2 * (f - 4 / 29))
    white = torch.tensor(_WHITE, dtype=lab.dtype, device=lab.device).view(3, 1, 1)
    m_inv = torch.linalg.inv(torch.tensor(_RGB_TO_XYZ, dtype=lab.dtype, device=lab.device))
    lin = torch.einsum("ij,...jhw->...ihw", m_inv, t * white).clamp(0, 1)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-12) ** (1 / 2.4) - 0.055).clamp(0, 1)


def split_lab(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB in [0, 1] -> (L, ab), both scaled to about -1..1."""
    lab = rgb_to_lab(rgb)
    return lab[..., :1, :, :] / L_SCALE - 1, lab[..., 1:, :, :] / AB_SCALE


def merge_lab(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Scaled (L, ab) back to RGB in [0, 1]."""
    return lab_to_rgb(torch.cat([(L + 1) * L_SCALE, ab * AB_SCALE], dim=-3))


def build_colorization_transforms(data_cfg):
    """Spatial augmentation only: colour jitter would change the target colours."""
    from torchvision.transforms import v2

    to_tensor = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    train = v2.Compose([
        v2.RandomRotation(data_cfg.rotation_degrees, fill=128),
        v2.RandomResizedCrop(data_cfg.image_size, scale=(data_cfg.crop_scale_min, 1.0), antialias=True),
        v2.RandomHorizontalFlip(p=data_cfg.hflip_prob),
        *to_tensor,
    ]) if data_cfg.augment else None
    evaluate = v2.Compose([v2.Resize(data_cfg.resize_size, antialias=True),
                           v2.CenterCrop(data_cfg.image_size), *to_tensor])
    return train or evaluate, evaluate


def is_grayscale(image, threshold: float = 0.001, size: int = 64) -> bool:
    """True for a stored-grayscale photo, or one with almost no coloured pixels (same rule as the EDA)."""
    import numpy as np

    if image.mode == "L":
        return True
    small = image.convert("RGB")
    small.thumbnail((size, size))
    arr = np.asarray(small, dtype=np.float32) / 255.0
    return float(((arr.max(-1) - arr.min(-1)) > 0.08).mean()) < threshold


def find_grayscale(hf_dataset, cache_file: str | Path | None = None) -> list[int]:
    """Row indices of grayscale photos; computed once, then read from the cache file."""
    from datasets import Image as HFImage
    from PIL import Image

    if cache_file and Path(cache_file).exists():
        return json.loads(Path(cache_file).read_text())
    raw = hf_dataset.cast_column("image", HFImage(decode=False))
    found = []
    for i in range(len(raw)):
        rec = raw[i]["image"]
        img = Image.open(io.BytesIO(rec["bytes"])) if rec.get("bytes") else Image.open(rec["path"])
        img.draft("RGB", (128, 128))
        if is_grayscale(img):
            found.append(i)
    if cache_file:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_file).write_text(json.dumps(found))
    return found


class CUBColorizationDataset(Dataset):
    """Returns (L, ab): the grayscale input and its colours, both scaled to about -1..1."""

    def __init__(self, hf_dataset, indices: list[int], transform):
        self.data = hf_dataset.select_columns(["image"])
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        image = self.data[int(self.indices[i])]["image"].convert("RGB")
        return split_lab(self.transform(image))


@dataclass
class ColorizationData:
    train: CUBColorizationDataset
    val: CUBColorizationDataset
    test: CUBColorizationDataset
    grayscale: dict[str, list[int]] = field(default_factory=dict)

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def build_colorization_data(cfg, train_hf=None, test_hf=None) -> ColorizationData:
    """Same split and duplicate exclusions as classification, minus the grayscale photos."""
    d = cfg.data
    train_hf = train_hf if train_hf is not None else load_cub(d.train_dataset, d.cache_dir)
    test_hf = test_hf if test_hf is not None else load_cub(d.test_dataset, d.cache_dir)
    split = load_split(d.splits_dir, expected_rows=len(train_hf))
    excl = load_exclusions(d.exclusions_file)
    cache = Path(cfg.experiment.output_dir) / "cache"
    gray = {"train": find_grayscale(train_hf, cache / "grayscale_train.json"),
            "test": find_grayscale(test_hf, cache / "grayscale_test.json")}

    def keep(indices, *drops):
        drop = set().union(*drops)
        return [i for i in indices if i not in drop]

    train_tf, eval_tf = build_colorization_transforms(d)
    return ColorizationData(
        train=CUBColorizationDataset(train_hf, keep(split.train_indices, excl["train"], gray["train"]), train_tf),
        val=CUBColorizationDataset(train_hf, keep(split.val_indices, excl["val"], gray["train"]), eval_tf),
        test=CUBColorizationDataset(test_hf, keep(range(len(test_hf)), excl["test"], gray["test"]), eval_tf),
        grayscale=gray,
    )
