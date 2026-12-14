"""Fine-tune an Ultralytics detector (RT-DETR-L, YOLOv8n) with Gaussian-noise augmentation,
using EXACTLY the recipe of the baseline run (its args.yaml), changing only the seed,
the output name and the noise augmentation.

Noise: with probability --noise-p per training sample, add zero-mean Gaussian noise with a
standard deviation drawn uniformly from [--noise-min, --noise-max] on a 0-1 intensity scale
(same as the Faster R-CNN run), applied after mosaic / HSV / flip, training data only,
independently per channel and clipped to [0, 255]. Validation images stay clean.

Windows note: dataloader workers are spawned and re-import this file, so the patch below is
at module level on purpose; training is under the __main__ guard.

Examples (from the repository root):
  # quick visual check (a few minutes): look at runs\\noise_check\\train_batch0.jpg afterwards
  python extra_experiments/train_ultralytics_noise.py --base-args runs/bdd100k_finetune_final\\rtdetr_l_bdd100k\\args.yaml --name noise_check --epochs 1 --fraction 0.003 --seed 42

  # real runs
  python extra_experiments/train_ultralytics_noise.py --base-args runs/bdd100k_finetune_final\\rtdetr_l_bdd100k\\args.yaml --name rtdetr_l_noise_s42 --seed 42
"""
import argparse
import os
import random
from pathlib import Path

import torch
import yaml
from ultralytics.data.base import BaseDataset

# Settings travel through environment variables: dataloader workers on Windows are spawned,
# re-import this module, and would otherwise see the defaults (no noise) instead of the CLI values.
_NOISE = {
    "p": float(os.environ.get("NOISE_AUG_P", "0")),
    "lo": float(os.environ.get("NOISE_AUG_MIN", "0.04")),
    "hi": float(os.environ.get("NOISE_AUG_MAX", "0.30")),
}
_orig_getitem = BaseDataset.__getitem__


def _noisy_getitem(self, index):
    item = _orig_getitem(self, index)
    # only the training dataset has augment=True; the validation dataset stays clean
    if getattr(self, "augment", False) and _NOISE["p"] > 0 and random.random() < _NOISE["p"]:
        img = item["img"]                       # uint8 tensor, C x H x W, values 0-255
        sigma = random.uniform(_NOISE["lo"], _NOISE["hi"]) * 255.0
        noisy = img.float() + torch.randn(img.shape, dtype=torch.float32) * sigma
        item["img"] = noisy.clamp_(0, 255).round_().to(torch.uint8)
    return item


BaseDataset.__getitem__ = _noisy_getitem

# keys that appear in a saved args.yaml but are not accepted back as training arguments
_DROP = {"save_dir", "task", "mode"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-args", required=True, help="args.yaml of the baseline run")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise-p", type=float, default=0.5)
    ap.add_argument("--noise-min", type=float, default=0.04)
    ap.add_argument("--noise-max", type=float, default=0.30)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--data", default="data/bdd100k_yolo/bdd100k.yaml")
    ap.add_argument("--model", default=None,
                    help="starting weights (default: take from args.yaml, resolved in the current folder)")
    ap.add_argument("--epochs", type=int, default=None, help="override only for quick checks")
    ap.add_argument("--fraction", type=float, default=None, help="override only for quick checks")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.base_args, encoding="utf-8"))
    model_name = a.model or cfg["model"]
    if not Path(model_name).exists():
        cand = Path.cwd() / Path(model_name).name
        if cand.exists():
            model_name = str(cand)
    args = {k: v for k, v in cfg.items() if k not in _DROP and k != "model"}
    args.update(data=a.data, project=a.project, name=a.name, seed=a.seed, exist_ok=False, resume=False)
    if a.epochs is not None:
        args["epochs"] = a.epochs
    if a.fraction is not None:
        args["fraction"] = a.fraction
    _NOISE.update(p=a.noise_p, lo=a.noise_min, hi=a.noise_max)
    os.environ["NOISE_AUG_P"] = str(a.noise_p)       # inherited by the dataloader workers
    os.environ["NOISE_AUG_MIN"] = str(a.noise_min)
    os.environ["NOISE_AUG_MAX"] = str(a.noise_max)

    print(f"Model: {model_name}")
    print(f"Noise: p={a.noise_p}, sigma in [{a.noise_min}, {a.noise_max}] (0-1 scale)")
    print("Recipe from", a.base_args, "-> epochs", args["epochs"], "batch", args["batch"],
          "patience", args["patience"], "seed", args["seed"])

    from ultralytics import RTDETR, YOLO
    model = (RTDETR if "rtdetr" in Path(model_name).name.lower() else YOLO)(model_name)
    model.train(**args)


if __name__ == "__main__":
    main()
