import pytest

torch = pytest.importorskip("torch")

from src.data.captioning import (BOS, EOS, PAD, UNK, CaptionDataset, build_vocab, caption_lists, collate, decode,
                                 encode, extract_features)
from src.data.transforms import build_eval_transform
from src.models.scratch_cnn import ScratchCNN
from src.utils.config import Config

from .test_transforms_and_datasets import _fake_cub

CAPS = [["a red bird", "a small red bird"], ["a blue bird", "a red bird with wings"]]


def test_vocab_keeps_frequent_words_after_specials():
    itos = build_vocab(CAPS, min_count=2)
    assert itos[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert set(itos[4:]) == {"a", "bird", "red"}


def test_encode_decode_round_trip_and_unknown_words():
    itos = build_vocab(CAPS, min_count=1)
    stoi = {w: i for i, w in enumerate(itos)}
    ids = encode("a red bird", stoi)
    assert ids[0] == BOS and ids[-1] == EOS and decode(ids, itos) == "a red bird"
    assert encode("a purple bird", stoi)[2] == UNK


def test_encode_respects_max_length():
    stoi = {w: i for i, w in enumerate(build_vocab([["a " * 50]], min_count=1))}
    assert len(encode("a " * 50, stoi, max_len=10)) == 10


def test_dataset_and_collate_pad_captions():
    caps = [["a red bird"], ["a small red bird with wings"]]
    stoi = {w: i for i, w in enumerate(build_vocab(caps, min_count=1))}
    ds = CaptionDataset(torch.randn(2, 49, 8).half(), caps, stoi, train=False)
    feats, tokens, idx = collate([ds[0], ds[1]])
    assert feats.shape == (2, 49, 8) and feats.dtype == torch.float32
    assert tokens.shape[0] == 2 and tokens[0, -1] == PAD and idx.tolist() == [0, 1]


def test_extract_features_shape_and_cache(tmp_path):
    hf = _fake_cub(5, 2)
    cfg = Config()
    cfg.data.image_size, cfg.data.resize_size = 64, 64
    encoder = ScratchCNN(widths=[8, 16, 32, 64], blocks_per_stage=1)
    cache = tmp_path / "feats.pt"
    feats = extract_features(encoder, hf, range(5), build_eval_transform(cfg.data), "cpu", cache, num_workers=0)
    assert feats.shape == (5, 4, 64) and cache.exists()
    assert torch.equal(extract_features(None, hf, range(5), None, "cpu", cache), feats)


def test_caption_lists_cleans_each_caption():
    assert caption_lists(_fake_cub(3, 1), [0, 2]) == [["a bird"], ["a bird"]]
