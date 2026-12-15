from __future__ import annotations

import numpy as np


def topk_correct(logits, targets, k: int) -> int:
    k = min(k, logits.shape[1])
    topk = logits.topk(k, dim=1).indices
    return int((topk == targets.view(-1, 1)).any(dim=1).sum())


def classification_metrics(logits, targets, num_classes: int | None = None) -> dict[str, float]:
    """Accuracy, top-5 accuracy and macro precision/recall/F1 from logits."""
    from sklearn.metrics import precision_recall_fscore_support

    preds = logits.argmax(dim=1).cpu().numpy()
    y = targets.cpu().numpy()
    labels = np.arange(num_classes or logits.shape[1])
    p, r, f1, _ = precision_recall_fscore_support(y, preds, labels=labels, average="macro", zero_division=0)
    n = len(y)
    return {
        "accuracy": float((preds == y).mean()),
        "top5_accuracy": topk_correct(logits, targets, 5) / n,
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
    }


def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3, device=None, dtype=None):
    import torch

    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim_per_image(pred, target, data_range: float = 1.0):
    """Mean SSIM of each image in a batch (Wang et al., 2004; 11x11 Gaussian window)."""
    import torch.nn.functional as F

    c = pred.shape[1]
    w = _gaussian_window(channels=c, device=pred.device, dtype=pred.dtype)
    blur = lambda x: F.conv2d(x, w, groups=c)  # noqa: E731
    mu_x, mu_y = blur(pred), blur(target)
    var_x = blur(pred * pred) - mu_x ** 2
    var_y = blur(target * target) - mu_y ** 2
    cov = blur(pred * target) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return ssim.flatten(1).mean(1)


def colorization_per_image(pred_rgb, target_rgb, max_psnr: float = 100.0):
    """Per-image [MAE, PSNR, SSIM] for RGB images in [0, 1]; MAE is in 0..255 pixel units."""
    import torch

    diff = (pred_rgb - target_rgb).flatten(1)
    mae = diff.abs().mean(1) * 255
    mse = diff.pow(2).mean(1)
    psnr = (10 * torch.log10(1.0 / mse.clamp(min=1e-12))).clamp(max=max_psnr)
    return torch.stack([mae, psnr, ssim_per_image(pred_rgb, target_rgb)], dim=1)


def colorization_metrics(per_image) -> dict[str, float]:
    """Averages of the per-image values from :func:`colorization_per_image`."""
    mae, psnr, ssim = per_image.float().mean(0).tolist()
    return {"mae": mae, "psnr": psnr, "ssim": ssim}


def bleu_scores(references: list[list[str]], hypotheses: list[str]) -> dict[str, float]:
    """Corpus BLEU-1..4: each generated caption against all reference captions of its image."""
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    refs = [[r.split() for r in rs] for rs in references]
    hyps = [h.split() for h in hypotheses]
    smooth = SmoothingFunction().method1
    weights = [(1, 0, 0, 0), (0.5, 0.5, 0, 0), (1 / 3, 1 / 3, 1 / 3, 0), (0.25, 0.25, 0.25, 0.25)]
    return {f"bleu{n}": corpus_bleu(refs, hyps, weights=w, smoothing_function=smooth)
            for n, w in enumerate(weights, start=1)}


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(references: list[list[str]], hypotheses: list[str]) -> float:
    """Mean ROUGE-L F1 (longest common subsequence), taking the best-matching reference per image."""
    scores = []
    for refs, hyp in zip(references, hypotheses):
        h, best = hyp.split(), 0.0
        for ref in refs:
            r = ref.split()
            lcs = _lcs(r, h)
            if lcs:
                p, rec = lcs / len(h), lcs / len(r)
                best = max(best, 2 * p * rec / (p + rec))
        scores.append(best)
    return sum(scores) / max(len(scores), 1)
