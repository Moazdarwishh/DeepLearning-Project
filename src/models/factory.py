from __future__ import annotations

from pathlib import Path

from .base import Classifier, Encoder
from .registry import build_encoder


def build_classifier(model_cfg) -> Classifier:
    encoder = build_encoder(model_cfg.name, pretrained=model_cfg.pretrained, **model_cfg.params)
    if model_cfg.freeze_backbone:
        encoder.freeze()
    return Classifier(encoder, num_classes=model_cfg.num_classes, dropout=model_cfg.dropout)


def count_parameters(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def load_classifier(checkpoint: str | Path, device="cpu"):
    """Rebuild a trained classifier from its best.pt (the config is stored in the checkpoint)."""
    import torch

    from src.utils.config import config_from_dict

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    cfg.model.freeze_backbone = False
    cfg.model.pretrained = False
    model = build_classifier(cfg.model)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), cfg, ckpt


def load_encoder(checkpoint: str | Path, freeze: bool = False, device="cpu") -> tuple[Encoder, dict]:
    """The trained encoder of a Milestone 1 classifier, plus the normalisation it was trained with."""
    model, cfg, ckpt = load_classifier(checkpoint, device)
    encoder = model.encoder
    if freeze:
        encoder.freeze()
    info = {"name": cfg.model.name, "params": cfg.model.params, "norm_mean": ckpt["norm_mean"],
            "norm_std": ckpt["norm_std"], "checkpoint": str(checkpoint)}
    return encoder, info


def build_colorizer(cfg):
    """U-Net around the Milestone 1 encoder in ``model.encoder_checkpoint`` (or a fresh encoder without one).

    With a checkpoint, ``cfg.model.name`` and ``cfg.model.params`` are set to that encoder's, so the saved
    config is enough to rebuild the model later.
    """
    from src.data.transforms import normalization_stats

    from .colorization import ColorizationUNet

    m = cfg.model
    if m.encoder_checkpoint:
        encoder, info = load_encoder(m.encoder_checkpoint, freeze=m.freeze_backbone)
        m.name, m.params, m.pretrained = info["name"], dict(info["params"]), False
        mean, std = info["norm_mean"], info["norm_std"]
    else:
        encoder = build_encoder(m.name, pretrained=m.pretrained, **m.params)
        if m.freeze_backbone:
            encoder.freeze()
        mean, std = normalization_stats(cfg.data)
    return ColorizationUNet(encoder, mean, std)
