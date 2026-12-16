import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nltk")
from PIL import Image

from src.data.splits import make_stratified_split, save_split
from src.pipelines import captioning as pipe
from src.utils.config import load_config

from .test_transforms_and_datasets import _fake_cub


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import pathlib
    repo = pathlib.Path(__file__).resolve().parents[1]
    train_hf, test_hf = _fake_cub(40, 4), _fake_cub(12, 4, offset=1000)
    split = make_stratified_split([int(x) for x in train_hf["label"]], 0.25, seed=0)
    save_split(split, tmp_path)
    excl = tmp_path / "exclusions.json"
    excl.write_text(json.dumps({"exclude": []}))
    cfg = load_config(repo / "configs/caption_scratch.yaml", [
        f"data.splits_dir={tmp_path}", f"data.exclusions_file={excl}", f"experiment.output_dir={tmp_path}",
        "data.image_size=64", "data.resize_size=64", "data.batch_size=8", "data.num_workers=0",
        "model.encoder_checkpoint=None", "model.name=scratch_cnn", "model.pretrained=false",
        "model.params={'widths':[8,16,32,64],'blocks_per_stage':1}", "train.epochs=2", "tracking.backend=none"])
    data = pipe.build_caption_data(cfg, "cpu", train_hf=train_hf, test_hf=test_hf)
    return cfg, data


def test_configs_are_valid():
    for name in ("caption_resnet50", "caption_scratch"):
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg.experiment.task == "captioning" and cfg.model.encoder_checkpoint.endswith("best.pt")


def test_build_data_caches_features_and_vocab(tiny, tmp_path):
    _, data = tiny
    assert data["itos"][:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert data["train"]["features"].shape[1:] == (4, 64)
    assert len(data["test"]["captions"]) == 12 and (tmp_path / "cache").exists()


def test_train_evaluate_predict(tiny, tmp_path):
    cfg, data = tiny
    summary = pipe.train(cfg, data=data)
    run_dir = tmp_path / "runs" / summary["run"]
    assert (run_dir / "best.pt").exists() and "val/bleu4" in summary["best_val"]
    assert (run_dir / "curves.png").exists()
    assert all("lr" in row for row in json.loads((run_dir / "history.json").read_text()))

    result = pipe.evaluate(run_dir / "best.pt", "test", data=data)
    assert result["num_images"] == 12 and "test/rouge_l" in result["metrics"]
    assert (run_dir / "examples_test.png").exists() and (run_dir / "captions_test.json").exists()

    img = tmp_path / "bird.png"
    Image.new("RGB", (80, 70), (180, 60, 40)).save(img)
    assert isinstance(pipe.predict(run_dir / "best.pt", img)[0], str)


def test_cli_knows_captioning_commands():
    from src.cli import _load_pipelines
    from src.utils.commands import HANDLERS

    _load_pipelines()
    assert {("train", "captioning"), ("evaluate", "captioning"), ("predict", "captioning")} <= set(HANDLERS)


def test_caption_curves_plot_old_history_without_lr(tmp_path):
    from src.visualization.training_plots import plot_caption_history

    history = [{"epoch": e, "train/loss": 4.0 - e / 10, "val/loss": 4.1 - e / 20} for e in range(1, 6)]
    assert plot_caption_history(history, tmp_path / "curves.png", "old run", best_epoch=5).exists()
