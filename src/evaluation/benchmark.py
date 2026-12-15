"""Compare our best models with well-known open-source models on the same test images and metrics.

  python -m src.evaluation.benchmark --task colorization --checkpoint outputs/runs/color-resnet50/best.pt
  python -m src.evaluation.benchmark --task captioning --checkpoint outputs/runs/caption-resnet50/best.pt
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ZHANG_REPO = "https://github.com/richzhang/colorization"
BLIP = "Salesforce/blip-image-captioning-base"


def subset(total: int, n: int) -> list[int]:
    """n indices spread evenly over the whole test set (every species is covered)."""
    return torch.linspace(0, total - 1, min(n, total)).long().tolist()


def zhang_eccv16(device, repo_dir: str = "cache/colorization"):
    """Zhang, Isola & Efros (ECCV 2016), pretrained on ImageNet, from the authors' repository."""
    if not Path(repo_dir).exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", ZHANG_REPO, repo_dir], check=True)
    sys.path.insert(0, repo_dir)
    from colorizers import eccv16

    return eccv16(pretrained=True).to(device).eval()


def save_colorization_examples(rows: dict, out_path: Path, n: int = 4) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, len(rows), figsize=(2.6 * len(rows), 2.6 * n), squeeze=False, layout="constrained")
    for j, (name, images) in enumerate(rows.items()):
        for i in range(n):
            axes[i, j].imshow(images[i].permute(1, 2, 0).cpu().numpy())
            axes[i, j].axis("off")
        axes[0, j].set_title(name)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path


@torch.no_grad()
def benchmark_colorization(checkpoint: str, n: int = 1000, batch_size: int = 32) -> dict:
    from torch.utils.data import DataLoader, Subset

    from src.data.colorization import build_colorization_data, merge_lab
    from src.evaluation.metrics import colorization_metrics, colorization_per_image
    from src.pipelines.colorization import load_colorizer

    ours, cfg, device = load_colorizer(checkpoint)
    zhang = zhang_eccv16(device)
    test = build_colorization_data(cfg).test
    loader = DataLoader(Subset(test, subset(len(test), n)), batch_size=batch_size, num_workers=cfg.data.num_workers)
    scores, examples = {"gray": [], "zhang_eccv16": [], "ours": []}, None
    for L, ab in loader:
        L, ab = L.to(device), ab.to(device)
        # Zhang's model takes L in 0..100 at 256x256 and returns ab in -110..110
        L256 = F.interpolate((L + 1) * 50, size=256, mode="bilinear", align_corners=False)
        ab_zhang = F.interpolate(zhang(L256), size=L.shape[-2:], mode="bilinear", align_corners=False) / 110
        images = {"gray": merge_lab(L, torch.zeros_like(ab)), "zhang_eccv16": merge_lab(L, ab_zhang),
                  "ours": merge_lab(L, ours(L).float())}
        true = merge_lab(L, ab)
        for name, pred in images.items():
            scores[name].append(colorization_per_image(pred, true).cpu())
        examples = examples or {**images, "real": true}
    out = Path(checkpoint).parent
    save_colorization_examples(examples, out / "benchmark_examples.png")
    return {"num_images": len(loader.dataset),
            "metrics": {name: colorization_metrics(torch.cat(s)) for name, s in scores.items()}}


@torch.no_grad()
def benchmark_captioning(checkpoint: str, n: int = 1000, batch_size: int = 32) -> dict:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    from src.data.captions import clean_caption
    from src.evaluation.metrics import bleu_scores, rouge_l
    from src.pipelines.captioning import build_caption_data, generate_all, load_captioner
    from src.utils.reproducibility import get_device

    device = get_device()
    ours, itos, cfg = load_captioner(checkpoint, device)
    data = build_caption_data(cfg, device, splits=("test",))
    picks = subset(len(data["indices"]["test"]), n)
    references = [data["test"]["captions"][i] for i in picks]

    # BLIP (Li et al., 2022), pretrained on 129M image-text pairs, sees the raw photo
    processor = BlipProcessor.from_pretrained(BLIP)
    blip = BlipForConditionalGeneration.from_pretrained(BLIP).to(device).eval()
    images = data["sources"]["test"].select_columns(["image"])
    blip_captions = []
    for s in range(0, len(picks), batch_size):
        batch = [images[int(data["indices"]["test"][i])]["image"].convert("RGB") for i in picks[s:s + batch_size]]
        tokens = blip.generate(**processor(images=batch, return_tensors="pt").to(device), max_new_tokens=30)
        blip_captions += [clean_caption(c) for c in processor.batch_decode(tokens, skip_special_tokens=True)]

    generated = {"blip_base": blip_captions, "ours": generate_all(ours, data["test"]["features"][picks], itos, device)}
    examples = [{"real": references[i][0], **{name: g[i] for name, g in generated.items()}}
                for i in subset(len(picks), 6)]
    return {"num_images": len(picks), "examples": examples,
            "metrics": {name: {**bleu_scores(references, g), "rouge_l": rouge_l(references, g)}
                        for name, g in generated.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["colorization", "captioning"], required=True)
    parser.add_argument("--checkpoint", required=True, help="our best.pt for this task")
    parser.add_argument("--num-images", type=int, default=1000)
    args = parser.parse_args(argv)

    run = benchmark_colorization if args.task == "colorization" else benchmark_captioning
    result = run(args.checkpoint, args.num_images)
    out = Path(args.checkpoint).parent / "benchmark_test.json"
    out.write_text(json.dumps({"checkpoint": args.checkpoint, **result}, indent=2))
    print(f"Benchmark on {result['num_images']} test images")
    for name, m in result["metrics"].items():
        print(f"  {name:14s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    for e in result.get("examples", []):
        print("\n" + "\n".join(f"  {k:10s}: {v}" for k, v in e.items()))
    print(f"Saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
