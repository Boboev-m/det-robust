"""
view_dawn_boxes.py

Draws DAWN ground-truth boxes (and optionally one model's predictions) on a few images
so you can check how riders / bicycles / motorcycles are labelled.

By default it picks images that contain a bicycle or motorcycle together with a person,
because that is where the BDD100K-fine-tuned models lose the most.

Colours: GT = green (person), blue (bicycle), orange (motorcycle), grey (other classes);
predictions (--predictions) are drawn in red with the score.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLORS = {  # BGR
    "person": (60, 200, 60),
    "bicycle": (230, 120, 30),
    "motorcycle": (30, 140, 250),
}
OTHER = (150, 150, 150)


def stem(name):
    return Path(str(name)).stem.lower()


def draw_boxes(img, df, color_of, thickness, show_score=False):
    for r in df.itertuples(index=False):
        p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        color = color_of(r.class_name)
        cv2.rectangle(img, p1, p2, color, thickness)
        label = r.class_name + (f" {r.confidence:.2f}" if show_score else "")
        cv2.putText(img, label, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)


def main(a):
    gt = pd.read_csv(a.gt)
    gt["stem"] = gt["image"].map(stem)

    paths = {}
    for p in Path(a.images).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            paths[stem(p.name)] = p

    counts = gt.groupby("stem")["class_name"].agg(lambda s: set(s))
    if a.weather:
        manifest = pd.read_csv(a.manifest)
        keep = set(manifest.loc[manifest["weather"] == a.weather, "image"].map(stem))
        counts = counts[counts.index.isin(keep)]

    candidates = [s for s, c in counts.items()
                  if "person" in c and ({"bicycle", "motorcycle"} & c) and s in paths]
    if not candidates:
        candidates = [s for s in counts.index if s in paths]
    rng = np.random.RandomState(a.seed)
    chosen = list(rng.choice(candidates, size=min(a.n, len(candidates)), replace=False))

    preds = None
    if a.predictions:
        preds = pd.read_csv(a.predictions)
        preds = preds[(preds["model"] == a.pred_model) & (preds["confidence"] >= a.conf)].copy()
        preds["stem"] = preds["image"].map(stem)

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for s in chosen:
        img = cv2.imread(str(paths[s]))
        if img is None:
            continue
        scale = a.max_side / max(img.shape[:2])
        scale = min(scale, 1.0)

        def scaled(df):
            df = df.copy()
            for c in ("x1", "y1", "x2", "y2"):
                df[c] = df[c] * scale
            return df

        img = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
        draw_boxes(img, scaled(gt[gt["stem"] == s]), lambda c: COLORS.get(c, OTHER), 2)
        if preds is not None:
            sub = preds[(preds["stem"] == s) & preds["class_name"].isin(["person", "bicycle", "motorcycle"])]
            draw_boxes(img, scaled(sub.assign(confidence=sub["confidence"])), lambda c: (0, 0, 230), 1, True)

        cv2.imwrite(str(out / f"{s}.jpg"), img)
        print("saved", out / f"{s}.jpg", sorted(counts[s]))

    print(f"\n{len(chosen)} images written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--output-dir", default="results/dawn_boxes")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-side", type=int, default=1280)
    p.add_argument("--weather", default=None, help="Optionally one weather (needs --manifest)")
    p.add_argument("--manifest", default=None)
    p.add_argument("--predictions", default=None, help="Optional predictions CSV to overlay")
    p.add_argument("--pred-model", default="rtdetr-l")
    p.add_argument("--conf", type=float, default=0.3)
    main(p.parse_args())