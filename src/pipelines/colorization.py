from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.utils.commands import register
from src.utils.config import config_from_dict, load_config

from .classification import _run_dir


class GrayBaseline(nn.Module):
    """Predicts no colour at all: the 'leave it grey' reference every colorizer should beat."""

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(L).expand(-1, 2, -1, -1)


def train(cfg, resume: str | None = None, data=None) -> dict:
    from src.data.classification import build_dataloaders
    from src.data.colorization import build_colorization_data
    from src.models import build_colorizer, count_parameters
    from src.training.optim import build_optimizer, build_scheduler
    from src.training.tasks import ColorizationTask
    from src.training.trainer import Trainer
    from src.utils.reproducibility import get_device, git_commit_hash, set_seed
    from src.utils.tracking import build_tracker
    from src.visualization.colorization_plots import plot_colorization_history

    set_seed(cfg.experiment.seed)
    device = get_device()
    run_dir = _run_dir(cfg, resume)
    run_dir.mkdir(parents=True, exist_ok=True)

    model = build_colorizer(cfg)
    cfg.save(run_dir / "config.yaml")
    data = data or build_colorization_data(cfg)
    loaders = build_dataloaders(cfg, data)
    params = count_parameters(model)
    steps = len(loaders["train"])
    if cfg.train.limit_train_batches:
        steps = min(steps, cfg.train.limit_train_batches)
    optimizer = build_optimizer(model, cfg.train)
    scheduler = build_scheduler(optimizer, cfg.train, steps)

    tracker = build_tracker(cfg.tracking.backend, cfg.tracking.project, cfg.tracking.tracking_uri)
    extra = {"run.dir": str(run_dir), "run.device": str(device), "run.git_commit": git_commit_hash(),
             "model.params_total": params["total"], "model.params_trainable": params["trainable"],
             **{f"data.size_{k}": v for k, v in data.sizes().items()}}
    tracker.start_run(run_dir.name, {**cfg.flat(), **extra}, cfg.experiment.tags)

    print(f"Run dir   : {run_dir}")
    print(f"Encoder   : {cfg.model.name} from {cfg.model.encoder_checkpoint or '(not a Milestone 1 checkpoint)'}")
    print(f"Device    : {device}   |   params: {params['total']:,} ({params['trainable']:,} trainable)")
    print(f"Data      : {data.sizes()}   |   {steps} steps/epoch, batch {cfg.data.batch_size}")

    trainer = Trainer(model, ColorizationTask(), optimizer, scheduler, device, tracker, cfg.train, run_dir,
                      {"config": cfg.to_dict()})
    if resume:
        trainer.resume(resume)
    start = time.perf_counter()
    try:
        result = trainer.fit(loaders["train"], loaders["val"])
        train_time = time.perf_counter() - start
        best = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model_state"])
        val_metrics, _, _ = trainer.evaluate(loaders["val"], prefix="val")
        summary = {"run": run_dir.name, **result, "train_time_min": round(train_time / 60, 2),
                   "params": params, "best_val": val_metrics}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        curves = plot_colorization_history(trainer.history, run_dir / "curves.png", run_dir.name,
                                           result["best_epoch"])
        examples = save_examples(model, data.val, run_dir / "examples_val.png", device,
                                 f"{run_dir.name}: validation examples")
        tracker.log_metrics({f"best_{k}": v for k, v in val_metrics.items()})
        for artifact in (curves, examples, run_dir / "summary.json", run_dir / "history.json",
                         run_dir / "config.yaml"):
            tracker.log_artifact(artifact)
    finally:
        tracker.end_run()
    print(f"\nBest epoch {result['best_epoch']}: " + ", ".join(f"{k}={v:.4f}" for k, v in val_metrics.items()))
    print(f"Saved -> {run_dir}")
    return summary


def load_colorizer(checkpoint: str | Path, device=None):
    """Rebuild a trained colorizer from its best.pt (no Milestone 1 file needed)."""
    from src.models import build_colorizer
    from src.utils.reproducibility import get_device

    device = device or get_device()
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    cfg.model.encoder_checkpoint = None
    cfg.model.freeze_backbone = False
    model = build_colorizer(cfg)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), cfg, device


@torch.no_grad()
def save_examples(model, dataset, out_path: Path, device, title: str = "", n: int = 8) -> Path:
    from src.data.colorization import merge_lab
    from src.evaluation.metrics import colorization_per_image
    from src.visualization.colorization_plots import colorization_grid

    model.eval()
    picks = torch.linspace(0, len(dataset) - 1, min(n, len(dataset))).long().tolist()
    rows = []
    for i in picks:
        L, ab = dataset[i]
        L, ab = L.unsqueeze(0).to(device), ab.unsqueeze(0).to(device)
        pred = merge_lab(L, model(L).float())
        true = merge_lab(L, ab)
        psnr = colorization_per_image(pred, true)[0, 1].item()
        rows.append({"gray": merge_lab(L, torch.zeros_like(ab))[0], "pred": pred[0], "true": true[0],
                     "psnr": psnr})
    return colorization_grid(rows, out_path, title)


def evaluate(checkpoint: str | Path, split: str = "test", overrides: list[str] | None = None, data=None) -> dict:
    from src.data.classification import build_dataloaders
    from src.data.colorization import build_colorization_data
    from src.training.tasks import ColorizationTask
    from src.training.trainer import evaluate_model

    model, cfg, device = load_colorizer(checkpoint)
    cfg = config_from_dict(cfg.to_dict(), overrides)
    data = data or build_colorization_data(cfg)
    loader = build_dataloaders(cfg, data)[split]
    task = ColorizationTask()
    metrics, _, _ = evaluate_model(model, task, loader, device, prefix=split)
    baseline, _, _ = evaluate_model(GrayBaseline().to(device), task, loader, device, prefix=split)

    run_dir = Path(checkpoint).parent
    result = {"checkpoint": str(checkpoint), "split": split, "num_images": len(loader.dataset),
              "metrics": metrics, "gray_baseline": baseline}
    (run_dir / f"eval_{split}.json").write_text(json.dumps(result, indent=2))
    examples = save_examples(model, getattr(data, split), run_dir / f"examples_{split}.png", device,
                             f"{run_dir.name}: {split} examples")
    show = ("mae", "psnr", "ssim")
    print(f"{split} ({len(loader.dataset)} images): " +
          ", ".join(f"{k}={metrics[f'{split}/{k}']:.4f}" for k in show))
    print("gray baseline: " + ", ".join(f"{k}={baseline[f'{split}/{k}']:.4f}" for k in show))
    print(f"Saved -> {run_dir / f'eval_{split}.json'} and {examples}")
    return result


@torch.no_grad()
def predict(checkpoint: str | Path, image: str | Path, output: str | Path | None = None) -> list[Path]:
    from PIL import Image

    from src.data.colorization import build_colorization_transforms, merge_lab, split_lab
    from src.visualization.colorization_plots import colorization_grid

    model, cfg, device = load_colorizer(checkpoint)
    _, transform = build_colorization_transforms(cfg.data)
    image = Path(image)
    files = sorted(p for p in image.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) \
        if image.is_dir() else [image]
    out_dir = Path(output or Path(cfg.experiment.output_dir) / "predictions" / "colorization")
    saved = []
    for f in files:
        L, ab = split_lab(transform(Image.open(f).convert("RGB")).unsqueeze(0).to(device))
        row = {"gray": merge_lab(L, torch.zeros_like(ab))[0], "pred": merge_lab(L, model(L).float())[0],
               "true": merge_lab(L, ab)[0]}
        saved.append(colorization_grid([row], out_dir / f"{f.stem}_colorized.png", f.name))
        print(f"{f.name} -> {saved[-1]}")
    return saved


@register("train", "colorization")
def _cli_train(args) -> int:
    cfg = load_config(args.config, args.set)
    if cfg.experiment.task != "colorization":
        raise ValueError(f"Config is for task '{cfg.experiment.task}', not colorization")
    train(cfg, resume=args.resume)
    return 0


@register("evaluate", "colorization")
def _cli_evaluate(args) -> int:
    evaluate(args.checkpoint, args.split, args.set)
    return 0


@register("predict", "colorization")
def _cli_predict(args) -> int:
    predict(args.checkpoint, args.image, args.output)
    return 0
