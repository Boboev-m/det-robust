"""
dawn_person_split.py

Cheap diagnostic for the DAWN reversal (no training needed).

Question: is the loss of PERSON AP after fine-tuning concentrated in images that
contain two-wheelers (motorcycle / bicycle, where riders are labelled as 'person' in
DAWN but are a separate 'rider' class in BDD100K)?

  subset "with_twowheeler"    : DAWN images with at least one motorcycle or bicycle GT box
  subset "without_twowheeler" : all other DAWN images

For each detector, person-only COCO AP (IoU 0.50:0.95) is computed for the zero-shot
and the fine-tuned predictions on each subset, and the difference (fine-tuned minus
zero-shot) gets a paired image-level bootstrap 95% CI (default 200 resamples, seed 42).

Usage (from the project folder):
  python 04_evaluation/dawn_person_split.py ^
      --gt dawn_gt.csv ^
      --zeroshot results\\dawn_v3_pred\\zeroshot.csv ^
      --finetuned results\\dawn_v3_pred\\finetuned.csv ^
      --output-dir results\\dawn_person_split

The prediction CSVs need the columns image, model, class_name, confidence, x1, y1, x2, y2.
Use the same prediction files that the paper's DAWN table was computed from.
"""

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PERSON = 1
TWO_WHEELERS = {"motorcycle", "bicycle"}


def build_gt(gt_df, images):
    """images: list of image names (a bootstrap sample may repeat names)."""
    meta = gt_df.drop_duplicates("image").set_index("image")[["width", "height"]]
    by_image = {k: g for k, g in gt_df[gt_df["class_name"] == "person"].groupby("image")}
    imgs, anns, ann_id = [], [], 1
    for new_id, name in enumerate(images, start=1):
        imgs.append({"id": new_id, "file_name": name,
                     "width": int(meta.loc[name, "width"]),
                     "height": int(meta.loc[name, "height"])})
        g = by_image.get(name)
        if g is None:
            continue
        for r in g.itertuples():
            w, h = r.x2 - r.x1, r.y2 - r.y1
            if w <= 0 or h <= 0:
                continue
            anns.append({"id": ann_id, "image_id": new_id, "category_id": PERSON,
                         "bbox": [r.x1, r.y1, w, h], "area": w * h, "iscrowd": 0})
            ann_id += 1
    return {"images": imgs, "annotations": anns,
            "categories": [{"id": PERSON, "name": "person"}]}


def person_ap(gt_dict, pred_by_image, images):
    """Person AP for the (possibly repeated) image list."""
    if not gt_dict["annotations"]:
        return float("nan")
    dets = []
    for new_id, name in enumerate(images, start=1):
        g = pred_by_image.get(name)
        if g is None:
            continue
        for r in g.itertuples():
            w, h = r.x2 - r.x1, r.y2 - r.y1
            if w <= 0 or h <= 0:
                continue
            dets.append({"image_id": new_id, "category_id": PERSON,
                         "bbox": [float(r.x1), float(r.y1), float(w), float(h)],
                         "score": float(r.confidence)})
    if not dets:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.catIds = [PERSON]
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]) * 100.0


def prepare_preds(path, model):
    df = pd.read_csv(path)
    df = df[(df["model"] == model) & (df["class_name"] == "person")]
    return {k: g for k, g in df.groupby("image")}


def main(args):
    gt = pd.read_csv(args.gt)
    all_images = sorted(gt["image"].unique())
    two = set(gt[gt["class_name"].isin(TWO_WHEELERS)]["image"])
    subsets = {
        "with_twowheeler": [i for i in all_images if i in two],
        "without_twowheeler": [i for i in all_images if i not in two],
        "all": all_images,
    }
    person_gt = gt[gt["class_name"] == "person"]

    models = sorted(set(pd.read_csv(args.finetuned, usecols=["model"])["model"]))
    rng = np.random.RandomState(args.seed)
    rows = []

    for model in models:
        zs = prepare_preds(args.zeroshot, model)
        ft = prepare_preds(args.finetuned, model)
        for subset, images in subsets.items():
            n_boxes = int(person_gt["image"].isin(images).sum())
            base_gt = build_gt(gt, images)
            ap_zs = person_ap(base_gt, zs, images)
            ap_ft = person_ap(base_gt, ft, images)

            diffs = []
            for _ in range(args.bootstrap):
                sample = [images[i] for i in rng.randint(0, len(images), len(images))]
                g = build_gt(gt, sample)
                a, b = person_ap(g, zs, sample), person_ap(g, ft, sample)
                if not (np.isnan(a) or np.isnan(b)):
                    diffs.append(b - a)
            lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan))

            rows.append({
                "model": model, "subset": subset,
                "n_images": len(images), "n_person_boxes": n_boxes,
                "person_AP_zeroshot": round(ap_zs, 2),
                "person_AP_finetuned": round(ap_ft, 2),
                "diff_ft_minus_zs": round(ap_ft - ap_zs, 2),
                "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2),
            })
            print(rows[-1])

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "dawn_person_split.csv", index=False)
    print(f"\nSaved {out / 'dawn_person_split.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--zeroshot", required=True)
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--output-dir", default="results/dawn_person_split")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
