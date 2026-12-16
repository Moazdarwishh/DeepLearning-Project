from __future__ import annotations

from pathlib import Path


def load_cub(name: str, cache_dir: str | None = None):
    """Return the single split of an HF CUB repo as a ``datasets.Dataset``."""
    from datasets import DatasetDict, load_dataset

    ds = load_dataset(name, cache_dir=cache_dir)
    if isinstance(ds, DatasetDict):
        if len(ds) == 1:
            return next(iter(ds.values()))
        for preferred in ("train", "test", "validation"):
            if preferred in ds:
                return ds[preferred]
    return ds


def get_labels(ds) -> list[int]:
    """All labels without decoding images (fast column access)."""
    return [int(x) for x in ds["label"]]


def _pretty(raw: str) -> str:
    name = raw.split(".", 1)[-1] if raw[:3].isdigit() else raw
    return name.replace("_", " ").strip()


def get_class_names(ds, num_classes: int = 200) -> list[str]:
    """Class names from a ClassLabel feature, else from ``file_name`` folders, else 'class_i'."""
    feature = ds.features.get("label")
    names = getattr(feature, "names", None)
    if names and len(names) >= num_classes:
        return [_pretty(n) for n in names]

    if "file_name" in ds.column_names:
        found: dict[int, str] = {}
        for label, fname in zip(ds["label"], ds["file_name"]):
            parent = Path(str(fname)).parent.name
            if parent and int(label) not in found:
                found[int(label)] = _pretty(parent)
        if len(found) >= num_classes:
            return [found[i] for i in range(num_classes)]

    return [f"class_{i}" for i in range(num_classes)]


def split_captions(description: str) -> list[str]:
    """The ``description`` field holds 10 captions separated by newlines."""
    return [c.strip() for c in str(description).split("\n") if c.strip()]
