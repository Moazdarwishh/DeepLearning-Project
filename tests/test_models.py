import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from src.models import Classifier, Encoder, available_encoders, build_encoder, register_encoder


class _TinyEncoder(Encoder):
    out_channels = [8, 16]
    reductions = [2, 4]

    def __init__(self):
        super().__init__()
        self.s1 = nn.Conv2d(3, 8, 3, stride=2, padding=1)
        self.s2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)

    def forward_features(self, x):
        f1 = self.s1(x)
        return [f1, self.s2(f1)]


def test_encoder_contract_and_classifier():
    enc = _TinyEncoder()
    feats = enc.forward_features(torch.randn(2, 3, 32, 32))
    assert [f.shape[1] for f in feats] == enc.out_channels
    assert [32 // f.shape[-1] for f in feats] == enc.reductions
    logits = Classifier(enc, num_classes=200)(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 200)


def test_registry():
    register_encoder("_tiny_test")(_TinyEncoder)
    assert "_tiny_test" in available_encoders()
    assert isinstance(build_encoder("_tiny_test"), Encoder)


def _save_trained_scratch(tmp_path):
    from src.models import build_classifier
    from src.utils.config import Config

    cfg = Config()
    cfg.model.name, cfg.model.pretrained, cfg.model.num_classes = "scratch_cnn", False, 5
    cfg.model.params = {"widths": [8, 16, 32, 64], "blocks_per_stage": 1}
    model = build_classifier(cfg.model)
    path = tmp_path / "best.pt"
    torch.save({"config": cfg.to_dict(), "model_state": model.state_dict(),
                "norm_mean": (0.5, 0.5, 0.5), "norm_std": (0.25, 0.25, 0.25)}, path)
    return model, cfg, path


def test_load_encoder_returns_trained_weights(tmp_path):
    from src.models import load_encoder

    model, _, path = _save_trained_scratch(tmp_path)
    encoder, info = load_encoder(path)
    for (name, a), b in zip(model.encoder.state_dict().items(), encoder.state_dict().values()):
        assert torch.equal(a, b), name
    assert info["name"] == "scratch_cnn" and info["norm_mean"] == (0.5, 0.5, 0.5)
    assert len(encoder.forward_features(torch.randn(1, 3, 64, 64))) == 4


def test_load_encoder_can_freeze(tmp_path):
    from src.models import load_encoder

    _, _, path = _save_trained_scratch(tmp_path)
    frozen, _ = load_encoder(path, freeze=True)
    assert frozen.frozen and not any(p.requires_grad for p in frozen.parameters())
    trainable, _ = load_encoder(path)
    assert all(p.requires_grad for p in trainable.parameters())


def test_old_checkpoint_config_without_encoder_checkpoint_loads(tmp_path):
    from src.models import load_classifier

    _, cfg, path = _save_trained_scratch(tmp_path)
    ckpt = torch.load(path, weights_only=False)
    del ckpt["config"]["model"]["encoder_checkpoint"]
    torch.save(ckpt, path)
    _, loaded_cfg, _ = load_classifier(path)
    assert loaded_cfg.model.encoder_checkpoint is None and loaded_cfg.model.num_classes == 5
