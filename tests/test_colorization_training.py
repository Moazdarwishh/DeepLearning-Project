import json

import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from src.cli import main
from src.data.colorization import build_colorization_data
from src.data.splits import make_stratified_split, save_split
from src.pipelines import colorization as pipe
from src.utils.config import load_config

from .test_transforms_and_datasets import _fake_cub


@pytest.fixture()
def tiny(tmp_path):
    train_hf, test_hf = _fake_cub(48, 4), _fake_cub(16, 4, offset=1000)
    split = make_stratified_split([int(x) for x in train_hf["label"]], 0.25, seed=0)
    save_split(split, tmp_path)
    excl = tmp_path / "exclusions.json"
    excl.write_text(json.dumps({"exclude": []}))
    cfg = load_config("configs/color_scratch.yaml", [
        f"data.splits_dir={tmp_path}", f"data.exclusions_file={excl}", f"experiment.output_dir={tmp_path}",
        "data.image_size=64", "data.resize_size=72", "data.batch_size=4", "data.num_workers=0",
        "model.encoder_checkpoint=None", "model.name=scratch_cnn", "model.pretrained=false",
        "model.params={'widths':[8,16,32,64],'blocks_per_stage':1}",
        "train.epochs=1", "train.limit_train_batches=3", "train.limit_val_batches=2", "tracking.backend=none"])
    return cfg, build_colorization_data(cfg, train_hf, test_hf)


def test_configs_are_valid():
    for name in ("color_resnet50", "color_scratch"):
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg.experiment.task == "colorization" and cfg.train.monitor == "val/psnr"
        assert cfg.model.encoder_checkpoint.endswith("best.pt")


def test_train_evaluate_predict(tiny, tmp_path):
    cfg, data = tiny
    summary = pipe.train(cfg, data=data)
    run_dir = tmp_path / "runs" / summary["run"]
    for f in ("best.pt", "curves.png", "examples_val.png", "summary.json", "history.json"):
        assert (run_dir / f).exists(), f
    assert {"val/psnr", "val/ssim", "val/mae"} <= set(summary["best_val"])

    result = pipe.evaluate(run_dir / "best.pt", "test", data=data)
    assert result["num_images"] == len(data.test)
    assert result["gray_baseline"]["test/psnr"] > 0 and (run_dir / "examples_test.png").exists()

    img = tmp_path / "bird.png"
    Image.new("RGB", (90, 80), (180, 60, 40)).save(img)
    saved = pipe.predict(run_dir / "best.pt", img, tmp_path / "pred")
    assert saved[0].exists()


def test_gray_baseline_has_no_colour():
    L = torch.rand(2, 1, 8, 8)
    assert torch.equal(pipe.GrayBaseline()(L), torch.zeros(2, 2, 8, 8))


def test_cli_knows_colorization_commands():
    from src.cli import _load_pipelines
    from src.utils.commands import HANDLERS

    _load_pipelines()
    assert {("train", "colorization"), ("evaluate", "colorization"), ("predict", "colorization")} <= set(HANDLERS)
    with pytest.raises(ValueError):
        main(["train", "--task", "colorization", "--config", "configs/cls_scratch.yaml"])
