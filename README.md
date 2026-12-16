# From Pixels to Language

Final project for CSE485/CSE488 Deep Learning.

We train a CNN encoder on the CUB-200-2011 bird dataset and reuse it for three tasks:

1. **Classification:** predict the bird species (200 classes).
2. **Colorization:** add colour to a grayscale photo with a U-Net decoder on the encoder.
3. **Captioning:** describe the bird with a Transformer decoder on the frozen encoder.

Each task has a from-scratch encoder and a pretrained ResNet-50 encoder, compared side by side.

Data: [Multimodal-Fatima/CUB_train](https://huggingface.co/datasets/Multimodal-Fatima/CUB_train) and [Multimodal-Fatima/CUB_test](https://huggingface.co/datasets/Multimodal-Fatima/CUB_test) (200 species, ~5.9k train / ~5.8k test images, 10 captions per image).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The dataset is downloaded from Hugging Face the first time it is used.

## Usage

Everything runs through one command line entry point, `python -m src.cli`. Experiment settings live in `configs/`, and any value can be overridden with `--set section.key=value`.

Data preparation:

```bash
python -m src.cli data --action split --config configs/base.yaml
python -m src.cli data --action eda --config configs/base.yaml
python -m src.cli data --action augment-preview --config configs/cls_resnet50.yaml
```

Each run is saved in `outputs/runs/<name>/` (checkpoints, learning curves, metrics). An interrupted run can be resumed with `--resume outputs/runs/<name>/last.pt`.

### 1. Classification

Training:

```bash
python -m src.cli train --task classification --config configs/cls_scratch.yaml
python -m src.cli train --task classification --config configs/cls_resnet50_probe.yaml
python -m src.cli train --task classification --config configs/cls_resnet50.yaml
```

Architecture experiments (scratch CNN without residual connections, and ResNet-18):

```bash
python -m src.cli train --task classification --config configs/cls_scratch.yaml --set experiment.name=cls-scratch-plain "model.params={'widths': [64, 128, 256, 512], 'blocks_per_stage': 2, 'residual': False}"
python -m src.cli train --task classification --config configs/cls_resnet50.yaml --set experiment.name=cls-resnet18-ft model.name=resnet18
```

Evaluation and inference:

```bash
python -m src.cli evaluate --task classification --checkpoint outputs/runs/cls-resnet50-ft/best.pt --split test
python -m src.cli compare --task classification --runs outputs/runs/cls-scratch outputs/runs/cls-resnet50-ft --split test
python -m src.cli predict --task classification --checkpoint outputs/runs/cls-resnet50-ft/best.pt --image bird.jpg
python -m src.cli gradcam --task classification --checkpoint outputs/runs/cls-resnet50-ft/best.pt outputs/runs/cls-scratch/best.pt --split test
```

Hyperparameter search:

```bash
python -m src.cli tune --task classification --config configs/tune_grid.yaml
python -m src.cli tune --task classification --config configs/tune_random.yaml
python -m src.cli tune --task classification --compare outputs/tuning/tune-grid outputs/tuning/tune-random
```

### 2. Colorization

The encoder is loaded from a classification checkpoint (`model.encoder_checkpoint` in the config), so train the classifiers first.

```bash
python -m src.cli train --task colorization --config configs/color_resnet50.yaml
python -m src.cli train --task colorization --config configs/color_scratch.yaml
python -m src.cli evaluate --task colorization --checkpoint outputs/runs/color-resnet50/best.pt --split test
python -m src.cli predict --task colorization --checkpoint outputs/runs/color-resnet50/best.pt --image bird.jpg
```

`evaluate` reports PSNR, MAE and SSIM next to a "leave it grey" baseline and saves example images. `predict` takes an image or a folder, turns it grey, colorizes it and saves the grey input, the prediction and the original side by side in `outputs/predictions/colorization/` (or `--output`).

### 3. Captioning

The classification encoder is frozen; its features are computed once and cached in `cache/`.

```bash
python -m src.cli train --task captioning --config configs/caption_resnet50.yaml
python -m src.cli train --task captioning --config configs/caption_scratch.yaml
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/caption-resnet50/best.pt --split test
python -m src.cli predict --task captioning --checkpoint outputs/runs/caption-resnet50/best.pt --image bird.jpg
```

`evaluate` reports BLEU-1 to BLEU-4 and ROUGE-L and saves all generated captions and example images. `predict` prints a caption for an image or for every image in a folder.

### Benchmarking

Compares our best models with open-source models on the same 1,000 test images and the same metrics: Zhang et al. (ECCV 2016) for colorization and BLIP-base for captioning. Both are downloaded automatically.

```bash
python -m src.evaluation.benchmark --task colorization --checkpoint outputs/runs/color-resnet50/best.pt
python -m src.evaluation.benchmark --task captioning --checkpoint outputs/runs/caption-resnet50/best.pt
```

## Training on Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Moazdarwishh/DeepLearning-Project/blob/main/notebooks/colab_train.ipynb)

We trained on Colab T4 GPUs. `notebooks/colab_train.ipynb` clones the repo, saves outputs to Google Drive and runs the same commands as above. Select a GPU runtime before running it.

## Experiment tracking

Runs are logged with MLflow to `mlflow.db`. To browse them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Project structure

```
configs/        experiment configs
data/splits/    train/validation split and excluded images
notebooks/      Colab notebook
src/
  data/         dataset loading, EDA, caption cleaning, transforms, Lab colour pairs, caption vocabulary
  models/       encoders (scratch CNN, ResNet), classifier, colorization U-Net, caption decoder
  training/     trainer, optimizer, hyperparameter search
  evaluation/   metrics, result analysis, benchmarking
  pipelines/    train / evaluate / predict commands for each task
  visualization/ plots and Grad-CAM
  cli.py
tests/
```

## Results

All models were picked on the validation set; the test set was evaluated once. The full analysis is in the report.

### Classification

Official CUB-200-2011 test split (5,794 images, 224 px).

| Model | Trainable params | Test accuracy | Top-5 | Macro F1 |
|---|---|---|---|---|
| Scratch CNN | 11.3M | 50.4% | 78.2% | 0.500 |
| ResNet-50 (linear probe) | 0.41M | 69.8% | 91.7% | 0.699 |
| ResNet-50 (fine-tuned) | 23.9M | **83.1%** | **95.6%** | **0.830** |
| Scratch CNN without residual connections | 11.1M | 42.8% | 72.0% | 0.421 |
| ResNet-18 (fine-tuned) | 11.3M | 75.8% | 92.6% | 0.757 |

For comparison, Barz and Denzler (WACV 2020) report 82.5% for a fine-tuned ResNet-50 and 55.5% for one trained from scratch with label smoothing, both at 448 px.

Hyperparameter search on the linear probe (8 trials × 5 epochs each, same budget for both):

| Search | Best val accuracy | Mean | Trials to best |
|---|---|---|---|
| Grid | 65.1% | 59.6% | 5 |
| Random | 64.4% | 61.5% | 3 |

### Colorization

Test split without the 31 grayscale photos (5,762 images). MAE is on a 0-255 pixel scale.

| Model | PSNR (dB) | MAE | SSIM |
|---|---|---|---|
| ResNet-50 encoder + U-Net | **24.29** | **11.38** | **0.935** |
| Scratch CNN encoder + U-Net | 24.00 | 12.09 | 0.934 |
| Grey baseline (no colour) | 22.50 | 14.98 | 0.927 |

### Captioning

Test split (5,794 images), greedy decoding, each caption scored against all reference captions of its image.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|
| ResNet-50 encoder + Transformer | **0.909** | **0.781** | **0.643** | **0.512** | **0.614** |
| Scratch CNN encoder + Transformer | 0.898 | 0.757 | 0.616 | 0.487 | 0.602 |

### Benchmark against open-source models

Same 1,000 test images and the same metrics for every model.

| Task | Our model | Open-source model |
|---|---|---|
| Colorization (PSNR / MAE / SSIM) | **24.34 / 11.27 / 0.936** | Zhang et al. ECCV 2016: 21.97 / 14.79 / 0.921 |
| Captioning (BLEU-4 / ROUGE-L) | **0.521 / 0.621** | BLIP-base: 0.050 / 0.322 |

Zhang et al. choose vivid colours, which PSNR punishes when they differ from the photo. BLIP writes general captions ("a bird sitting on a branch") that share few words with the detailed CUB references.

**Final models:** `cls-resnet50-ft`, `color-resnet50` and `caption-resnet50`, all in the Google Drive folder below.

## Team

| Name | ID | GitHub | Contributions |
|---|---|---|---|
| Moaz Mohamed Zakaria | 22P0307 | [Moazdarwishh](https://github.com/Moazdarwishh) | Project setup (repo structure, configs, CLI, Colab notebook); data understanding and preparation (train/val split, EDA, duplicate and grayscale checks, caption cleaning, augmentation, data loaders); scratch CNN; grid search; Grad-CAM; loading the encoder from a classification checkpoint; captioning data (vocabulary, cached features); benchmarking |
| Ahmed Abbady | 22P0308 | [AhmmedAbbady](https://github.com/AhmmedAbbady) | Model development and training (scratch CNN, ResNet-50 linear probe and fine-tuning, training loop, evaluation metrics); Grad-CAM; report; colorization (Lab data, U-Net decoder, PSNR/MAE/SSIM, training and inference) |
| Anas Mansour | 22U0005 | [anasmansourr](https://github.com/anasmansourr) | Model development and training (scratch CNN, ResNet-50 linear probe and fine-tuning, training loop, evaluation metrics); Grad-CAM; report; captioning (Transformer decoder, BLEU and ROUGE-L, training and inference) |

Trained models and outputs: [Google Drive](https://drive.google.com/drive/folders/1Gx7MUBF5f2cXeDkD_xpO2NJaKUlT5Hx-?usp=sharing)
