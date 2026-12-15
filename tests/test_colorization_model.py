import pytest

torch = pytest.importorskip("torch")

from src.data.colorization import split_lab
from src.models import build_classifier, build_colorizer
from src.models.colorization import ColorizationUNet
from src.models.scratch_cnn import ScratchCNN
from src.utils.config import Config

SMALL = {"widths": [8, 16, 32, 64], "blocks_per_stage": 1}


def _model():
    return ColorizationUNet(ScratchCNN(**SMALL), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))


@pytest.mark.parametrize("size", [(64, 64), (96, 128), (224, 224)])
def test_output_is_ab_at_input_size(size):
    model = _model().eval()
    L = torch.rand(2, 1, *size) * 2 - 1
    ab = model(L)
    assert ab.shape == (2, 2, *size)
    assert ab.abs().max() <= 1


def test_works_with_resnet_encoder():
    from src.models import build_encoder

    model = ColorizationUNet(build_encoder("resnet18", pretrained=False), (0.5,) * 3, (0.25,) * 3).eval()
    assert model(torch.zeros(1, 1, 64, 64)).shape == (1, 2, 64, 64)


def test_encoder_sees_a_normalised_gray_photo():
    model = _model()
    L, _ = split_lab(torch.full((1, 3, 8, 8), 0.5))
    x = model.encoder_input(L)
    assert x.shape == (1, 3, 8, 8)
    assert torch.allclose(x, torch.zeros_like(x), atol=1e-3)


def test_gradients_reach_decoder_and_encoder():
    model = _model().train()
    loss = model(torch.rand(2, 1, 64, 64)).abs().mean()
    loss.backward()
    assert model.decoder.out.weight.grad is not None
    assert next(model.encoder.parameters()).grad is not None


def test_frozen_encoder_stays_in_eval_mode():
    encoder = ScratchCNN(**SMALL)
    encoder.freeze()
    model = ColorizationUNet(encoder, (0.5,) * 3, (0.25,) * 3).train()
    assert not model.encoder.training and model.decoder.training


def test_build_colorizer_from_milestone1_checkpoint(tmp_path):
    cfg = Config()
    cfg.model.name, cfg.model.pretrained, cfg.model.num_classes, cfg.model.params = "scratch_cnn", False, 5, SMALL
    classifier = build_classifier(cfg.model)
    path = tmp_path / "best.pt"
    torch.save({"config": cfg.to_dict(), "model_state": classifier.state_dict(),
                "norm_mean": (0.4, 0.5, 0.6), "norm_std": (0.2, 0.2, 0.2)}, path)

    new = Config()
    new.model.encoder_checkpoint = str(path)
    model = build_colorizer(new)
    assert new.model.name == "scratch_cnn" and new.model.params == SMALL and not new.model.pretrained
    assert torch.equal(model.encoder.stem[0][0].weight, classifier.encoder.stem[0][0].weight)
    assert torch.allclose(model.norm_mean.flatten(), torch.tensor([0.4, 0.5, 0.6]))



def test_saved_config_rebuilds_the_same_model(tmp_path):
    from src.utils.config import config_from_dict

    cfg = Config()
    cfg.model.name, cfg.model.pretrained, cfg.model.params = "scratch_cnn", False, SMALL
    model = build_colorizer(cfg)
    rebuilt = build_colorizer(config_from_dict(cfg.to_dict()))
    rebuilt.load_state_dict(model.state_dict())
    L = torch.rand(1, 1, 64, 64)
    assert torch.allclose(rebuilt.eval()(L), model.eval()(L))
