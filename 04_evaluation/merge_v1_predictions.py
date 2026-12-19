"""
merge_v1_predictions.py

Brings the earlier fog / motion_blur / defocus_blur / gaussian_noise predictions into the
layout used by the new runs:

    <output-root>/<corruption>/severity_N/predictions.csv   (all four models)

Two source layouts are supported:

  --layout per-model   (default) fine-tuned predictions saved per model, in the folders
                       corruptions, corruptions_faster_rcnn, corruptions_retinanet and
                       corruptions_rtdetr under --v1-root (e.g. results\\finetuned_final)

  --layout combined    zero-shot predictions where one file already holds all models:
                       <v1-root>/<corruption>/severity_N/predictions.csv
                       (e.g. results\\corruptions). Rows are read in chunks and only the
                       seven target classes are kept, which keeps the output small. The
                       evaluation ignores the other COCO classes anyway.

Only the images in --image-list are kept (e.g. the 1,250 daytime images).
Nothing in the source folders is modified.
"""

import argparse
from pathlib import Path

import pandas as pd

COLUMNS = ["image", "model", "class_name", "confidence", "x1", "y1", "x2", "y2"]

TARGET_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light",
}

# per-model layout: source folder -> model name expected in the "model" column
MODEL_FOLDERS = {
    "corruptions": "yolov8n",
    "corruptions_faster_rcnn": "faster_rcnn",
    "corruptions_retinanet": "retinanet",
    "corruptions_rtdetr": "rtdetr-l",
}

DEFAULT_CORRUPTIONS = ["fog", "motion_blur", "defocus_blur", "gaussian_noise"]
CHUNK_ROWS = 500_000


def read_image_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def merge_per_model(v1_root, corruption, severity, images, problems):
    frames = []

    for folder, model_name in MODEL_FOLDERS.items():
        source = v1_root / folder / corruption / f"severity_{severity}" / "predictions.csv"

        if not source.exists():
            problems.append(f"missing: {source}")
            continue

        df = pd.read_csv(source, usecols=COLUMNS)

        other = sorted(set(df["model"].unique()) - {model_name})
        if other:
            print(f"[NOTE] {folder}: also contains {other}; keeping only '{model_name}'")

        df = df[(df["model"] == model_name) & df["image"].isin(images)]

        if df.empty:
            problems.append(f"no rows for '{model_name}' in {source}")
            continue

        frames.append(df)

    if len(frames) != len(MODEL_FOLDERS):
        print(f"[INCOMPLETE] {corruption} severity {severity}: not written "
              f"({len(frames)}/{len(MODEL_FOLDERS)} models found)")
        return None

    return pd.concat(frames, ignore_index=True)


def merge_combined(v1_root, corruption, severity, images, problems):
    source = v1_root / corruption / f"severity_{severity}" / "predictions.csv"

    if not source.exists():
        problems.append(f"missing: {source}")
        return None

    frames = []
    for chunk in pd.read_csv(source, usecols=COLUMNS, chunksize=CHUNK_ROWS):
        chunk = chunk[chunk["image"].isin(images) & chunk["class_name"].isin(TARGET_CLASSES)]
        if not chunk.empty:
            frames.append(chunk)

    if not frames:
        problems.append(f"no matching rows in {source}")
        return None

    return pd.concat(frames, ignore_index=True)


def main(args):
    v1_root = Path(args.v1_root)
    output_root = Path(args.output_root)
    images = read_image_list(args.image_list)
    problems = []

    for corruption in args.corruptions:
        for severity in args.severities:
            target = output_root / corruption / f"severity_{severity}" / "predictions.csv"

            if target.exists():
                print(f"[SKIP] exists: {target}")
                continue

            if args.layout == "combined":
                merged = merge_combined(v1_root, corruption, severity, images, problems)
            else:
                merged = merge_per_model(v1_root, corruption, severity, images, problems)

            if merged is None:
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(target, index=False)

            counts = merged.groupby("model")["image"].nunique().to_dict()
            print(f"[OK] {corruption} severity {severity}: {len(merged)} rows, "
                  f"images per model {counts}")

    if problems:
        print("\nProblems:")
        for p in problems:
            print("  -", p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-root", required=True)
    parser.add_argument("--image-list", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--layout", choices=["per-model", "combined"], default="per-model")
    parser.add_argument("--corruptions", nargs="+", default=DEFAULT_CORRUPTIONS,
                        choices=DEFAULT_CORRUPTIONS)
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    main(parser.parse_args())