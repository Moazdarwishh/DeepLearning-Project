from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN, VAL = "#3b6ea8", "#e08a2e"


def plot_colorization_history(history: list[dict], out_path: Path, title: str = "",
                              best_epoch: int | None = None) -> Path:
    epochs = [r["epoch"] for r in history]

    def series(key):
        return [r.get(key) for r in history]

    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    axes[0].plot(epochs, series("train/loss"), color=TRAIN, label="train")
    axes[0].plot(epochs, series("val/loss"), color=VAL, label="val")
    axes[0].set_title("L1 loss on ab")
    axes[1].plot(epochs, series("val/psnr"), color=VAL, label="val")
    axes[1].set_title("PSNR (dB, higher is better)")
    axes[2].plot(epochs, series("val/ssim"), color=VAL, label="val")
    axes[2].set_title("SSIM (higher is better)")
    axes[3].plot(epochs, series("lr"), color="#555555")
    axes[3].set_title("Learning rate (decoder)")
    if all((v or 0) > 0 for v in series("lr")):
        axes[3].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.spines[["top", "right"]].set_visible(False)
        if best_epoch:
            ax.axvline(best_epoch, color="#999999", ls=":", lw=1)
    for ax in axes[:3]:
        ax.legend(frameon=False, fontsize=8)
    if title:
        fig.suptitle(title, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


def colorization_grid(rows: list[dict], out_path: Path, title: str = "") -> Path:
    """One row per image: grayscale input, prediction, ground truth (tensors 3xHxW in [0, 1])."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)), squeeze=False, layout="constrained")
    for ax_row, r in zip(axes, rows):
        for ax, key, label in zip(ax_row, ("gray", "pred", "true"), ("grayscale input", "prediction", "ground truth")):
            ax.imshow(r[key].permute(1, 2, 0).cpu().numpy())
            ax.set_title(f"{label}" + (f"  (PSNR {r['psnr']:.1f} dB)" if key == "pred" and "psnr" in r else ""),
                         fontsize=8)
            ax.axis("off")
    if title:
        fig.suptitle(title, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return out_path
