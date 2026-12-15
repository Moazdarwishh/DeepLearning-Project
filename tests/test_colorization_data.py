import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
from PIL import Image

from src.data.colorization import (build_colorization_data, find_grayscale, is_grayscale, lab_to_rgb, merge_lab,
                                   rgb_to_lab, split_lab)
from src.data.splits import make_stratified_split, save_split
from src.utils.config import load_config

from .test_transforms_and_datasets import _fake_cub


def test_lab_round_trip_is_lossless():
    rgb = torch.rand(2, 3, 16, 16)
    assert torch.allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-4)


def test_lab_matches_opencv():
    rgb = np.random.default_rng(0).random((16, 16, 3), dtype=np.float32)
    expected = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    ours = rgb_to_lab(torch.from_numpy(rgb).permute(2, 0, 1)).permute(1, 2, 0).numpy()
    assert np.abs(ours - expected).max() < 0.5


def test_split_and_merge_scaling():
    rgb = torch.rand(3, 8, 8)
    L, ab = split_lab(rgb)
    assert L.shape == (1, 8, 8) and ab.shape == (2, 8, 8)
    assert L.min() >= -1 and L.max() <= 1 and ab.abs().max() <= 1
    assert torch.allclose(merge_lab(L, ab), rgb, atol=1e-4)


def test_gray_rgb_has_no_colour():
    _, ab = split_lab(torch.full((3, 4, 4), 0.4))
    assert ab.abs().max() < 1e-3


def test_is_grayscale():
    assert is_grayscale(Image.new("L", (32, 32), 100))
    assert is_grayscale(Image.new("RGB", (32, 32), (90, 90, 90)))
    assert not is_grayscale(Image.new("RGB", (32, 32), (200, 40, 40)))


@pytest.fixture()
def fake_setup(tmp_path):
    train_hf, test_hf = _fake_cub(100, 10), _fake_cub(30, 10, offset=1000)
    split = make_stratified_split([int(x) for x in train_hf["label"]], 0.2, seed=0)
    save_split(split, tmp_path)
    excl = tmp_path / "exclusions.json"
    excl.write_text(json.dumps({"exclude": []}))
    cfg = load_config("configs/cls_resnet50.yaml", [
        f"data.splits_dir={tmp_path}", f"data.exclusions_file={excl}", f"experiment.output_dir={tmp_path}"])
    return cfg, train_hf, test_hf


def test_dataset_drops_grayscale_and_returns_l_ab(fake_setup):
    cfg, train_hf, test_hf = fake_setup
    data = build_colorization_data(cfg, train_hf, test_hf)
    assert data.grayscale["train"] == list(range(0, 100, 7))
    assert not set(data.grayscale["test"]) & set(data.test.indices)
    assert data.sizes()["test"] == 30 - len(data.grayscale["test"])
    L, ab = data.train[0]
    assert L.shape == (1, 224, 224) and ab.shape == (2, 224, 224)
    assert (Path(cfg.experiment.output_dir) / "cache" / "grayscale_train.json").exists()


def test_grayscale_cache_is_reused(tmp_path):
    cache = tmp_path / "gray.json"
    cache.write_text("[3, 5]")
    assert find_grayscale(_fake_cub(10, 2), cache) == [3, 5]
