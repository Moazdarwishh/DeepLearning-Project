import pytest

torch = pytest.importorskip("torch")

from src.data.captioning import BOS, EOS, PAD
from src.models.captioning import CaptionDecoder


def _model():
    return CaptionDecoder(feature_dim=16, vocab_size=20, d_model=32, heads=2, layers=1, max_len=10).eval()


def test_forward_scores_every_word():
    tokens = torch.tensor([[BOS, 5, 6, EOS], [BOS, 7, EOS, PAD]])
    assert _model()(torch.randn(2, 49, 16), tokens).shape == (2, 4, 20)


def test_words_cannot_see_future_words():
    model, feats = _model(), torch.randn(1, 49, 16)
    a = model(feats, torch.tensor([[BOS, 5, 6, 7]]))
    b = model(feats, torch.tensor([[BOS, 5, 9, 9]]))
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-5)
    assert not torch.allclose(a[:, 2:], b[:, 2:])


def test_padding_does_not_change_real_words():
    model, feats = _model(), torch.randn(1, 49, 16)
    short = model(feats, torch.tensor([[BOS, 5, EOS]]))
    padded = model(feats, torch.tensor([[BOS, 5, EOS, PAD, PAD]]))
    assert torch.allclose(short, padded[:, :3], atol=1e-5)


def test_generate_starts_with_bos_and_stops_at_max_len():
    out = _model().generate(torch.randn(3, 49, 16))
    assert out.shape[0] == 3 and out.shape[1] <= 10 and torch.all(out[:, 0] == BOS)


def test_generate_stops_after_eos():
    model = _model()
    with torch.no_grad():
        model.out.bias.fill_(-100)
        model.out.bias[EOS] = 100
    out = model.generate(torch.randn(2, 49, 16))
    assert out.tolist() == [[BOS, EOS], [BOS, EOS]]


def test_image_changes_the_prediction():
    model, tokens = _model(), torch.tensor([[BOS, 5]])
    assert not torch.allclose(model(torch.randn(1, 49, 16), tokens), model(torch.randn(1, 49, 16), tokens))
