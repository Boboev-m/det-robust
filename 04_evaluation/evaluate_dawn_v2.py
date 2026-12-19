"""
evaluate_dawn_v2.py

DAWN natural-weather evaluation with bootstrap confidence intervals and a paired
fine-tuned vs zero-shot comparison. Reuses the COCO / bootstrap code from
evaluate_corruption_results.py (keep both files in the same folder).

Six classes shared by DAWN and BDD100K are scored (person, bicycle, car, motorcycle,
bus, truck); traffic-light detections are ignored.

Inputs
  --gt            DAWN ground-truth CSV (columns: image, class_name, x1, y1, x2, y2)
  --manifest      dawn_images.csv (columns: image, weather)
  --zeroshot      one or more zero-shot predictions.csv (image, model, class_name,
                  confidence, x1, y1, x2, y2); all four models may be in one file
  --finetuned     one or more fine-tuned predictions.csv (optional)
Image names are matched by lower-case file stem, so "fog-001" and "fog-001.jpg" agree.

Outputs (in --output-dir)
  dawn_results.csv          setting, model, group (all/fog/rain/sand/snow), AP, AP50, CI
  dawn_finetune_effect.csv  fine-tuned minus zero-shot AP with paired 95% CI
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

import evaluate_corruption_results as E

DAWN_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
ID = E.CLASS_TO_ID  # same ids as the BDD100K evaluation (traffic light simply has no GT)


def stem(name):
    return Path(str(name)).stem.lower()


def build_gt(gt_df, images):
    """images: list of stems. Returns (COCO object, stem -> id)."""
    image_to_id = {s: i + 1 for i, s in enumerate(images)}
    gt = gt_df[gt_df["stem"].isin(image_to_id) & gt_df["class_name"].isin(DAWN_CLASSES)]

    w = (gt["x2"] - gt["x1"]).to_numpy(float)
    h = (gt["y2"] - gt["y1"]).to_numpy(float)
    keep = (w > 0) & (h > 0)
    gt, w, h = gt[keep], w[keep], h[keep]

    anns = [
        {
            "id": k + 1,
            "image_id": image_to_id[s],
            "category_id": ID[c],
            "bbox": [float(x), float(y), float(ww), float(hh)],
            "area": float(ww * hh),
            "iscrowd": 0,
        }
        for k, (s, c, x, y, ww, hh) in enumerate(
            zip(gt["stem"], gt["class_name"], gt["x1"], gt["y1"], w, h)
        )
    ]

    coco = COCO()
    coco.dataset = {
        "images": [{"id": i, "file_name": s} for s, i in image_to_id.items()],
        "annotations": anns,
        "categories": [{"id": ID[c], "name": c} for c in E.CLASSES],
    }
    with E.quiet():
        coco.createIndex()
    return coco, image_to_id


def read_preds(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p, usecols=E.PRED_COLUMNS)
        df = df[df["class_name"].isin(DAWN_CLASSES)].copy()
        df["image"] = df["image"].map(stem)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main(a):
    manifest = pd.read_csv(a.manifest)
    manifest["stem"] = manifest["image"].map(stem)
    manifest = manifest.drop_duplicates("stem")

    gt_df = pd.read_csv(a.gt)
    gt_df["stem"] = gt_df["image"].map(stem)

    settings = {"zeroshot": read_preds(a.zeroshot)}
    if a.finetuned:
        settings["finetuned"] = read_preds(a.finetuned)

    models = sorted(set.intersection(*[set(d["model"].unique()) for d in settings.values()]))
    weathers = sorted(manifest["weather"].unique())
    groups = {"all": list(manifest["stem"])}
    groups.update({w: list(manifest.loc[manifest["weather"] == w, "stem"]) for w in weathers})

    rng = np.random.default_rng(a.bootstrap_seed)
    rows, boots, class_rows = [], {}, []

    for group, images in groups.items():
        coco, image_to_id = build_gt(gt_df, images)
        n = len(images)
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=a.bootstrap).astype(np.float64)

        for setting, preds in settings.items():
            for model in models:
                sub = preds[(preds["model"] == model) & preds["image"].isin(image_to_id)]
                dets = E.create_coco_detections(sub, image_to_id)
                metrics, class_ap, per_image = E.evaluate_detections(coco, dets, keep_per_image=True)
                for cls in DAWN_CLASSES:
                    class_rows.append({"setting": setting, "model": model, "group": group,
                                       "class": cls, "AP": class_ap[cls] * 100})

                if per_image is None:
                    boot = np.full(a.bootstrap, np.nan)
                else:
                    boot = E.bootstrap_ap(per_image, weights)
                boots[(setting, model, group)] = boot

                lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan, np.nan)
                rows.append({
                    "setting": setting, "model": model, "group": group, "n_images": n,
                    "AP": metrics["AP"] * 100, "AP50": metrics["AP50"] * 100,
                    "AP_ci_low": lo * 100, "AP_ci_high": hi * 100,
                })
                print(f"{group:5s} {setting:9s} {model:12s} AP={metrics['AP']*100:5.2f} "
                      f"[{lo*100:5.2f}, {hi*100:5.2f}]")

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(2).to_csv(out / "dawn_results.csv", index=False)
    pc = pd.DataFrame(class_rows)
    pc.round(2).to_csv(out / "dawn_per_class.csv", index=False)
    wide = pc[pc["group"] == "all"].pivot_table(index=["model", "class"], columns="setting", values="AP")
    if "finetuned" in wide:
        wide["diff"] = wide["finetuned"] - wide["zeroshot"]
    print("\nPER-CLASS AP, all DAWN images")
    print(wide.round(1).to_string())

    if "finetuned" in settings:
        eff = []
        for group in groups:
            for model in models:
                d = (boots[("finetuned", model, group)] - boots[("zeroshot", model, group)]) * 100
                d = d[~np.isnan(d)]
                if d.size == 0:
                    continue
                lo, hi = np.percentile(d, [2.5, 97.5])
                zs = next(r for r in rows if (r["setting"], r["model"], r["group"]) == ("zeroshot", model, group))
                ft = next(r for r in rows if (r["setting"], r["model"], r["group"]) == ("finetuned", model, group))
                eff.append({
                    "group": group, "model": model,
                    "AP_zeroshot": zs["AP"], "AP_finetuned": ft["AP"],
                    "AP_diff": ft["AP"] - zs["AP"], "ci_low": lo, "ci_high": hi,
                    "ci_excludes_zero": bool(lo > 0 or hi < 0),
                })
        eff = pd.DataFrame(eff).round(2)
        eff.to_csv(out / "dawn_finetune_effect.csv", index=False)
        print("\nFINE-TUNED MINUS ZERO-SHOT (AP, 95% CI)")
        print(eff.to_string(index=False))

    print(f"\nSaved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--zeroshot", nargs="+", required=True)
    p.add_argument("--finetuned", nargs="+", default=None)
    p.add_argument("--output-dir", default="results/dawn_v2")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    main(p.parse_args())
