from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .captions import clean_caption
from .datasets import split_captions

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = range(4)
MAX_LEN = 30


def caption_lists(hf_dataset, indices) -> list[list[str]]:
    """The cleaned captions of each image (usually 10 per image)."""
    descriptions = hf_dataset.select_columns(["description"])
    return [[clean_caption(c) for c in split_captions(descriptions[int(i)]["description"])] for i in indices]


def build_vocab(captions: list[list[str]], min_count: int = 5) -> list[str]:
    """Word list: the special tokens, then every word seen at least ``min_count`` times."""
    counts = Counter(w for caps in captions for c in caps for w in c.split())
    return SPECIALS + sorted(w for w, n in counts.items() if n >= min_count)


def encode(caption: str, stoi: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    words = [stoi.get(w, UNK) for w in caption.split()][: max_len - 2]
    return [BOS] + words + [EOS]


def decode(ids, itos: list[str]) -> str:
    words = []
    for i in ids:
        i = int(i)
        if i == EOS:
            break
        if i not in (PAD, BOS):
            words.append(itos[i])
    return " ".join(words)


class _Images(Dataset):
    def __init__(self, hf_dataset, indices, transform):
        self.data, self.indices, self.transform = hf_dataset.select_columns(["image"]), list(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.transform(self.data[int(self.indices[i])]["image"].convert("RGB"))


@torch.no_grad()
def extract_features(encoder, hf_dataset, indices, transform, device, cache: str | Path | None = None,
                     batch_size: int = 64, num_workers: int = 2) -> torch.Tensor:
    """Run the frozen encoder once: one (49 x channels) grid of region features per image, saved to ``cache``."""
    if cache and Path(cache).exists():
        return torch.load(cache)
    encoder.eval().to(device)
    loader = DataLoader(_Images(hf_dataset, indices, transform), batch_size=batch_size, num_workers=num_workers)
    grids = [encoder.forward_features(x.to(device))[-1].flatten(2).transpose(1, 2).half().cpu() for x in loader]
    features = torch.cat(grids)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save(features, cache)
    return features


class CaptionDataset(Dataset):
    """(image features, token ids of one caption, image position); training picks a random caption each time."""

    def __init__(self, features: torch.Tensor, captions: list[list[str]], stoi: dict[str, int], train: bool):
        self.features, self.captions, self.stoi, self.train = features, captions, stoi, train

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, i):
        caps = self.captions[i]
        caption = random.choice(caps) if self.train else caps[0]
        return self.features[i].float(), torch.tensor(encode(caption, self.stoi)), i


def collate(batch):
    features, tokens, idx = zip(*batch)
    return torch.stack(features), pad_sequence(tokens, batch_first=True, padding_value=PAD), torch.tensor(idx)
