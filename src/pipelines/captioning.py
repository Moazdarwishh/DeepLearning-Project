from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.commands import register
from src.utils.config import config_from_dict, load_config

from .classification import _run_dir


def _encoder(cfg):
    """The frozen image encoder and the transform its images need."""
    from torchvision.transforms import v2

    from src.data.transforms import normalization_stats
    from src.models import build_encoder, load_encoder

    if cfg.model.encoder_checkpoint:
        encoder, info = load_encoder(cfg.model.encoder_checkpoint, freeze=True)
        mean, std = info["norm_mean"], info["norm_std"]
    else:
        encoder = build_encoder(cfg.model.name, pretrained=cfg.model.pretrained, **cfg.model.params)
        encoder.freeze()
        mean, std = normalization_stats(cfg.data)
    d = cfg.data
    transform = v2.Compose([v2.Resize(d.resize_size, antialias=True), v2.CenterCrop(d.image_size), v2.ToImage(),
                            v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])
    return encoder, transform


def build_caption_data(cfg, device, splits=("train", "val", "test"), train_hf=None, test_hf=None) -> dict:
    """Captions and cached encoder features per split, plus the vocabulary built from training captions."""
    from src.data.captioning import build_vocab, caption_lists, extract_features
    from src.data.classification import load_exclusions
    from src.data.datasets import load_cub
    from src.data.splits import load_split

    d = cfg.data
    train_hf = train_hf if train_hf is not None else load_cub(d.train_dataset, d.cache_dir)
    split = load_split(d.splits_dir, expected_rows=len(train_hf))
    excl = load_exclusions(d.exclusions_file)
    indices = {"train": [i for i in split.train_indices if i not in set(excl["train"])],
               "val": [i for i in split.val_indices if i not in set(excl["val"])]}
    sources = {"train": train_hf, "val": train_hf}
    if "test" in splits:
        test_hf = test_hf if test_hf is not None else load_cub(d.test_dataset, d.cache_dir)
        indices["test"] = [i for i in range(len(test_hf)) if i not in set(excl["test"])]
        sources["test"] = test_hf

    encoder, transform = _encoder(cfg)
    tag = Path(cfg.model.encoder_checkpoint).parent.name if cfg.model.encoder_checkpoint else cfg.model.name
    out = {"itos": build_vocab(caption_lists(train_hf, split.train_indices)), "sources": sources,
           "indices": indices, "transform": transform, "encoder": encoder}
    for s in splits:
        out[s] = {"captions": caption_lists(sources[s], indices[s]),
                  "features": extract_features(encoder, sources[s], indices[s], transform, device,
                                               Path("cache") / f"features_{tag}_{s}.pt",
                                               num_workers=d.num_workers)}
    return out


def _loader(cfg, part, stoi, train: bool) -> DataLoader:
    from src.data.captioning import CaptionDataset, collate

    return DataLoader(CaptionDataset(part["features"], part["captions"], stoi, train),
                      batch_size=cfg.data.batch_size, shuffle=train, collate_fn=collate)


def generate_all(model, features: torch.Tensor, itos, device, batch_size: int = 128) -> list[str]:
    from src.data.captioning import decode

    model.eval()
    out = []
    for i in range(0, len(features), batch_size):
        tokens = model.generate(features[i:i + batch_size].float().to(device))
        out += [decode(t[1:], itos) for t in tokens.cpu()]
    return out


def caption_metrics(model, part, itos, device) -> tuple[dict, list[str]]:
    from src.evaluation.metrics import bleu_scores, rouge_l

    generated = generate_all(model, part["features"], itos, device)
    return {**bleu_scores(part["captions"], generated), "rouge_l": rouge_l(part["captions"], generated)}, generated


def train(cfg, data=None) -> dict:
    from src.data.captioning import PAD
    from src.models.captioning import CaptionDecoder
    from src.training.optim import build_optimizer, build_scheduler
    from src.utils.reproducibility import get_device, git_commit_hash, set_seed
    from src.utils.tracking import build_tracker
    from src.visualization.training_plots import plot_caption_history

    set_seed(cfg.experiment.seed)
    device = get_device()
    run_dir = _run_dir(cfg, None)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")
    data = data or build_caption_data(cfg, device, splits=("train", "val"))
    itos = data["itos"]
    stoi = {w: i for i, w in enumerate(itos)}
    train_loader, val_loader = _loader(cfg, data["train"], stoi, True), _loader(cfg, data["val"], stoi, False)

    feature_dim = data["train"]["features"].shape[-1]
    model = CaptionDecoder(feature_dim, len(itos)).to(device)
    optimizer = build_optimizer(model, cfg.train)
    scheduler = build_scheduler(optimizer, cfg.train, len(train_loader))
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg.train.label_smoothing)

    def step_loss(feats, tokens):
        logits = model(feats.to(device), tokens[:, :-1].to(device))
        return criterion(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1).to(device))

    tracker = build_tracker(cfg.tracking.backend, cfg.tracking.project, cfg.tracking.tracking_uri)
    tracker.start_run(run_dir.name, {**cfg.flat(), "run.dir": str(run_dir), "run.git_commit": git_commit_hash(),
                                     "vocab_size": len(itos), "feature_dim": feature_dim}, cfg.experiment.tags)
    print(f"Run dir : {run_dir}\nDevice  : {device}  |  vocabulary {len(itos)} words  |  "
          f"{sum(p.numel() for p in model.parameters()):,} decoder parameters")
    history, best, bad, start = [], float("inf"), 0, time.perf_counter()
    try:
        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            total, lr = 0.0, optimizer.param_groups[0]["lr"]
            for feats, tokens, _ in train_loader:
                loss = step_loss(feats, tokens)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += loss.item()
            model.eval()
            with torch.no_grad():
                val = sum(step_loss(f, t).item() for f, t, _ in val_loader) / len(val_loader)
            row = {"epoch": epoch, "lr": lr, "train/loss": total / len(train_loader), "val/loss": val}
            history.append(row)
            tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            improved = val < best
            if improved:
                best, bad = val, 0
                torch.save({"model_state": model.state_dict(), "itos": itos, "feature_dim": feature_dim,
                            "config": cfg.to_dict(), "epoch": epoch}, run_dir / "best.pt")
            else:
                bad += 1
            print(f"epoch {epoch:>3}/{cfg.train.epochs}  train_loss={row['train/loss']:.4f}  val_loss={val:.4f}"
                  + ("  *best*" if improved else ""), flush=True)
            if bad >= cfg.train.early_stopping_patience:
                print(f"Early stopping: val loss did not improve for {bad} epochs.")
                break

        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model_state"])
        metrics, _ = caption_metrics(model, data["val"], itos, device)
        summary = {"run": run_dir.name, "best_val_loss": best, "epochs_run": len(history),
                   "train_time_min": round((time.perf_counter() - start) / 60, 2),
                   "best_val": {f"val/{k}": v for k, v in metrics.items()}}
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        best_epoch = min(history, key=lambda r: r["val/loss"])["epoch"]
        curves = plot_caption_history(history, run_dir / "curves.png", run_dir.name, best_epoch)
        tracker.log_metrics({f"best_val/{k}": v for k, v in metrics.items()})
        for artifact in (curves, run_dir / "summary.json", run_dir / "history.json"):
            tracker.log_artifact(artifact)
    finally:
        tracker.end_run()
    print("Validation: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()) + f"\nSaved -> {run_dir}")
    return summary


def load_captioner(checkpoint: str | Path, device):
    from src.models.captioning import CaptionDecoder

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = CaptionDecoder(ckpt["feature_dim"], len(ckpt["itos"]))
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt["itos"], config_from_dict(ckpt["config"])


def save_examples(data, split: str, generated: list[str], out_path: Path, n: int = 6) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = torch.linspace(0, len(generated) - 1, min(n, len(generated))).long().tolist()
    fig, axes = plt.subplots(len(picks), 1, figsize=(7, 4.2 * len(picks)), squeeze=False, layout="constrained")
    images = data["sources"][split].select_columns(["image"])
    for ax, i in zip(axes[:, 0], picks):
        ax.imshow(images[int(data["indices"][split][i])]["image"].convert("RGB"))
        refs = data[split]["captions"][i][:2]
        ax.set_title(f"generated: {generated[i]}\nreal: {refs[0]}\nreal: {refs[-1]}", fontsize=8, loc="left")
        ax.axis("off")
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate(checkpoint: str | Path, split: str = "test", overrides: list[str] | None = None, data=None) -> dict:
    from src.utils.reproducibility import get_device

    device = get_device()
    model, itos, cfg = load_captioner(checkpoint, device)
    cfg = config_from_dict(cfg.to_dict(), overrides)
    data = data or build_caption_data(cfg, device, splits=(split,))
    metrics, generated = caption_metrics(model, data[split], itos, device)
    run_dir = Path(checkpoint).parent
    result = {"checkpoint": str(checkpoint), "split": split, "num_images": len(generated),
              "metrics": {f"{split}/{k}": v for k, v in metrics.items()}}
    (run_dir / f"eval_{split}.json").write_text(json.dumps(result, indent=2))
    (run_dir / f"captions_{split}.json").write_text(json.dumps(
        [{"generated": g, "references": r} for g, r in zip(generated, data[split]["captions"])], indent=1))
    examples = save_examples(data, split, generated, run_dir / f"examples_{split}.png")
    print(f"{split} ({len(generated)} images): " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    print(f"Saved -> {run_dir / f'eval_{split}.json'} and {examples}")
    return result


@torch.no_grad()
def predict(checkpoint: str | Path, image: str | Path) -> list[str]:
    from PIL import Image

    from src.data.captioning import decode
    from src.utils.reproducibility import get_device

    device = get_device()
    model, itos, cfg = load_captioner(checkpoint, device)
    encoder, transform = _encoder(cfg)
    encoder.to(device).eval()
    image = Path(image)
    files = sorted(p for p in image.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) \
        if image.is_dir() else [image]
    captions = []
    for f in files:
        x = transform(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
        feats = encoder.forward_features(x)[-1].flatten(2).transpose(1, 2)
        captions.append(decode(model.generate(feats)[0, 1:].cpu(), itos))
        print(f"{f.name}: {captions[-1]}")
    return captions


@register("train", "captioning")
def _cli_train(args) -> int:
    cfg = load_config(args.config, args.set)
    if cfg.experiment.task != "captioning":
        raise ValueError(f"Config is for task '{cfg.experiment.task}', not captioning")
    train(cfg)
    return 0


@register("evaluate", "captioning")
def _cli_evaluate(args) -> int:
    evaluate(args.checkpoint, args.split, args.set)
    return 0


@register("predict", "captioning")
def _cli_predict(args) -> int:
    predict(args.checkpoint, args.image)
    return 0
