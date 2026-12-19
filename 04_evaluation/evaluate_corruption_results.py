"""
evaluate_corruption_results.py

COCO-style evaluation of corruption predictions, with optional image-level
bootstrap confidence intervals.

What it produces (all in --output-dir):
  corruption_overall_results.csv      one row per model x corruption x severity
                                      (AP, AP50, AP75, AP_small/medium/large, AR, clean_AP,
                                       AP_drop, rPC_*; + CI columns when --bootstrap is used)
  corruption_per_class_results.csv    per-class AP (+ clean_AP and rPC_AP when clean
                                      predictions are supplied)
  clean_reference.csv                 clean metrics per model on the SAME images
                                      (only with --clean-predictions)
  ap_table_absolute.csv               absolute AP (%) : rows = corruption/severity, cols = models
  rpc_table.csv                       rPC (%)         : rows = corruption/severity, cols = models
  summary_by_model_corruption.csv     mean AP and mean rPC per model and corruption, plus "overall"
  bootstrap_summary.csv               CIs for mean rPC (per corruption and overall)    [--bootstrap]
  bootstrap_model_comparison.csv      paired differences in overall mean rPC           [--bootstrap]
  bootstrap_samples.npz               raw bootstrap values for paired run comparisons  [--bootstrap --save-bootstrap]

Clean reference
  Preferred: --clean-predictions <csv> [<csv> ...]. The clean AP is then computed on exactly
  the images in --image-list (important for subsets such as the daytime-only list) and the
  bootstrap can resample clean and corrupted results together (paired).
  Fallback: --clean-baseline <csv> (the old clean_baseline_overall.csv).

Bootstrap
  Images are resampled with replacement (the same resamples are used for every model,
  condition and the clean reference, so comparisons are paired). The AP of each resample is
  computed from the per-image COCO matches, which gives the same AP as COCOeval on the
  duplicated image set but is much faster. A self-check compares the bootstrap routine
  (unit weights) with COCOeval and prints a warning if they disagree.
"""

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ============================================================
# CONSTANTS
# ============================================================

CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
]

CLASS_TO_ID = {name: idx + 1 for idx, name in enumerate(CLASSES)}

CORRUPTIONS = [
    "fog",
    "rain",
    "motion_blur",
    "defocus_blur",
    "gaussian_noise",
    "low_light",
]

DEFAULT_SEVERITIES = [1, 2, 3, 4, 5]

PRED_COLUMNS = [
    "image",
    "model",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]

SCALAR_METRICS = [
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR_1",
    "AR_10",
    "AR_100",
    "AR_small",
    "AR_medium",
    "AR_large",
]

REC_THRS = np.linspace(0.0, 1.0, 101)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def nan_metrics():
    return {name: np.nan for name in SCALAR_METRICS}


# ============================================================
# INPUT HELPERS
# ============================================================

def read_image_list(path):
    with open(path, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    return list(dict.fromkeys(names))


def read_predictions(paths, selected_images, models=None):
    """Read one or more prediction CSVs, keep only target classes and selected images."""
    selected = set(selected_images)
    frames = []

    for path in paths:
        df = pd.read_csv(path, usecols=PRED_COLUMNS)
        df = df[df["image"].isin(selected) & df["class_name"].isin(CLASSES)]
        if models:
            df = df[df["model"].isin(models)]
        frames.append(df)

    if not frames:
        return pd.DataFrame(columns=PRED_COLUMNS)

    return pd.concat(frames, ignore_index=True)


# ============================================================
# COCO GROUND TRUTH / DETECTIONS
# ============================================================

def create_coco_gt(gt_df, selected_images, output_json):
    image_to_id = {name: idx + 1 for idx, name in enumerate(selected_images)}

    in_subset = gt_df[gt_df["image"].isin(image_to_id)]

    image_info = in_subset[
        ["image", "image_width", "image_height"]
    ].drop_duplicates("image")

    images = [
        {
            "id": image_to_id[row.image],
            "file_name": row.image,
            "width": int(row.image_width),
            "height": int(row.image_height),
        }
        for row in image_info.itertuples(index=False)
    ]

    missing = len(image_to_id) - len(images)
    if missing > 0:
        print(
            f"[WARNING] {missing} listed images have no ground-truth rows "
            f"and are excluded from the evaluation."
        )

    boxes = in_subset[in_subset["class_name"].isin(CLASS_TO_ID)]
    width = (boxes["x2"] - boxes["x1"]).to_numpy(dtype=float)
    height = (boxes["y2"] - boxes["y1"]).to_numpy(dtype=float)
    boxes = boxes[(width > 0) & (height > 0)]

    x1 = boxes["x1"].to_numpy(dtype=float)
    y1 = boxes["y1"].to_numpy(dtype=float)
    w = (boxes["x2"] - boxes["x1"]).to_numpy(dtype=float)
    h = (boxes["y2"] - boxes["y1"]).to_numpy(dtype=float)
    img_ids = boxes["image"].map(image_to_id).to_numpy()
    cat_ids = boxes["class_name"].map(CLASS_TO_ID).to_numpy()

    annotations = [
        {
            "id": k + 1,
            "image_id": int(img_ids[k]),
            "category_id": int(cat_ids[k]),
            "bbox": [float(x1[k]), float(y1[k]), float(w[k]), float(h[k])],
            "area": float(w[k] * h[k]),
            "iscrowd": 0,
        }
        for k in range(len(boxes))
    ]

    coco_dict = {
        "info": {"description": f"BDD100K robustness subset ({len(images)} images)"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": CLASS_TO_ID[name], "name": name} for name in CLASSES
        ],
    }

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    import json

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f)

    return image_to_id


def create_coco_detections(pred_df, image_to_id):
    df = pred_df[
        pred_df["image"].isin(image_to_id) & pred_df["class_name"].isin(CLASS_TO_ID)
    ]

    x1 = df["x1"].to_numpy(dtype=float)
    y1 = df["y1"].to_numpy(dtype=float)
    w = (df["x2"] - df["x1"]).to_numpy(dtype=float)
    h = (df["y2"] - df["y1"]).to_numpy(dtype=float)
    keep = (w > 0) & (h > 0)

    img_ids = df["image"].map(image_to_id).to_numpy()[keep]
    cat_ids = df["class_name"].map(CLASS_TO_ID).to_numpy()[keep]
    scores = df["confidence"].to_numpy(dtype=float)[keep]
    x1, y1, w, h = x1[keep], y1[keep], w[keep], h[keep]

    return [
        {
            "image_id": int(img_ids[k]),
            "category_id": int(cat_ids[k]),
            "bbox": [float(x1[k]), float(y1[k]), float(w[k]), float(h[k])],
            "score": float(scores[k]),
        }
        for k in range(len(img_ids))
    ]


# ============================================================
# PER-IMAGE MATCH DATA (for the bootstrap)
# ============================================================

def extract_per_image(evaluator):
    """
    Pull the per-image COCO matching results (area range 'all', maxDets=100)
    out of an evaluated COCOeval object and sort detections by score.
    """
    p = evaluator.params
    n_img = len(p.imgIds)
    n_area = len(p.areaRng)
    n_thr = len(p.iouThrs)

    per_category = []

    for k in range(len(p.catIds)):
        scores, img_idx, tps, fps = [], [], [], []
        npig_img = np.zeros(n_img, dtype=np.float64)

        for i in range(n_img):
            e = evaluator.evalImgs[k * n_area * n_img + i]  # area index 0 = 'all'
            if e is None:
                continue

            npig_img[i] = np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)

            n_dt = len(e["dtScores"])
            if n_dt == 0:
                continue

            dtm = np.asarray(e["dtMatches"])
            dt_ignore = np.asarray(e["dtIgnore"]).astype(bool)

            scores.append(np.asarray(e["dtScores"], dtype=np.float64))
            img_idx.append(np.full(n_dt, i, dtype=np.int64))
            tps.append((dtm != 0) & ~dt_ignore)
            fps.append((dtm == 0) & ~dt_ignore)

        if scores:
            scores = np.concatenate(scores)
            order = np.argsort(-scores, kind="mergesort")
            img_idx = np.concatenate(img_idx)[order]
            tp = np.concatenate(tps, axis=1)[:, order].astype(np.float32)
            fp = np.concatenate(fps, axis=1)[:, order].astype(np.float32)
        else:
            img_idx = np.zeros(0, dtype=np.int64)
            tp = np.zeros((n_thr, 0), dtype=np.float32)
            fp = np.zeros((n_thr, 0), dtype=np.float32)

        per_category.append(
            {"img": img_idx, "tp": tp, "fp": fp, "npig_img": npig_img}
        )

    return per_category


def bootstrap_ap(per_category, weights):
    """
    AP (0-1) for each row of `weights` (B x n_images image multiplicities).
    Categories without ground truth in a resample are skipped, as in COCOeval.
    """
    n_boot = weights.shape[0]
    out = np.full(n_boot, np.nan)

    for b in range(n_boot):
        w = weights[b]
        cat_aps = []

        for cat in per_category:
            npig = float((w * cat["npig_img"]).sum())
            if npig == 0:
                continue

            n_det = cat["img"].shape[0]
            n_thr = cat["tp"].shape[0]

            if n_det == 0:
                cat_aps.append(0.0)
                continue

            wd = w[cat["img"]]
            tp = np.cumsum(cat["tp"] * wd, axis=1, dtype=np.float64)
            fp = np.cumsum(cat["fp"] * wd, axis=1, dtype=np.float64)

            rc = tp / npig
            pr = tp / (tp + fp + np.spacing(1))
            pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]

            total = 0.0
            for t in range(n_thr):
                inds = np.searchsorted(rc[t], REC_THRS, side="left")
                valid = inds < n_det
                q = np.zeros(len(REC_THRS))
                q[valid] = pr[t, inds[valid]]
                total += q.mean()

            cat_aps.append(total / n_thr)

        if cat_aps:
            out[b] = float(np.mean(cat_aps))

    return out


# ============================================================
# COCO EVALUATION
# ============================================================

def evaluate_detections(coco_gt, detections, keep_per_image=False):
    """
    Returns (scalar metrics, per-class AP dict, per-image data or None).
    Per-class AP is read from the same evaluation (no second COCOeval pass).
    """
    if len(detections) == 0:
        return nan_metrics(), {c: np.nan for c in CLASSES}, None

    with quiet():
        coco_dt = coco_gt.loadRes(detections)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    stats = evaluator.stats.copy()
    metrics = dict(zip(SCALAR_METRICS, [float(s) for s in stats]))

    precision = evaluator.eval["precision"]  # T x R x K x A x M
    class_ap = {}

    for name in CLASSES:
        k = evaluator.params.catIds.index(CLASS_TO_ID[name])
        values = precision[:, :, k, 0, -1]
        values = values[values > -1]
        class_ap[name] = float(values.mean()) if values.size else np.nan

    per_image = extract_per_image(evaluator) if keep_per_image else None

    return metrics, class_ap, per_image


# ============================================================
# CLEAN REFERENCE
# ============================================================

def load_clean_baseline_csv(path):
    df = pd.read_csv(path)
    clean = {}

    for _, row in df.iterrows():
        clean[row["model"]] = {
            metric: float(row[metric])
            for metric in [
                "AP",
                "AP50",
                "AP75",
                "AP_small",
                "AP_medium",
                "AP_large",
                "AR_100",
            ]
        }
        clean[row["model"]]["per_class"] = None

    return clean


def compute_clean_reference(coco_gt, image_to_id, clean_df, want_boot):
    clean = {}
    clean_images = {}

    for model in sorted(clean_df["model"].unique()):
        detections = create_coco_detections(
            clean_df[clean_df["model"] == model], image_to_id
        )
        metrics, class_ap, per_image = evaluate_detections(
            coco_gt, detections, keep_per_image=want_boot
        )
        metrics["per_class"] = class_ap
        clean[model] = metrics
        clean_images[model] = per_image
        print(f"[CLEAN] {model}: AP={metrics['AP'] * 100:.2f}")

    return clean, clean_images


# ============================================================
# ROBUSTNESS METRICS
# ============================================================

def safe_ratio(value, reference):
    if reference is not None and reference > 0:
        return value / reference * 100.0
    return np.nan


def add_robustness_metrics(row, clean_map):
    model = row["model"]

    if model not in clean_map:
        return row

    clean = clean_map[model]

    row["clean_AP"] = clean["AP"]
    row["AP_drop"] = clean["AP"] - row["AP"]
    row["rPC_AP"] = safe_ratio(row["AP"], clean["AP"])

    row["clean_AP50"] = clean["AP50"]
    row["AP50_drop"] = clean["AP50"] - row["AP50"]
    row["rPC_AP50"] = safe_ratio(row["AP50"], clean["AP50"])

    for metric in ["AP_small", "AP_medium", "AP_large"]:
        row[f"clean_{metric}"] = clean[metric]
        row[f"{metric}_drop"] = clean[metric] - row[metric]
        row[f"rPC_{metric}"] = safe_ratio(row[metric], clean[metric])

    return row


# ============================================================
# TABLES
# ============================================================

def build_tables(overall_df, output_dir):
    if overall_df.empty:
        return

    ap = overall_df.pivot_table(
        index=["corruption", "severity"], columns="model", values="AP"
    ) * 100.0
    ap.round(2).to_csv(output_dir / "ap_table_absolute.csv")

    if "rPC_AP" in overall_df.columns:
        rpc = overall_df.pivot_table(
            index=["corruption", "severity"], columns="model", values="rPC_AP"
        )
        rpc.round(2).to_csv(output_dir / "rpc_table.csv")

    rows = []

    for (model, corruption), group in overall_df.groupby(["model", "corruption"]):
        rows.append(
            {
                "model": model,
                "corruption": corruption,
                "n_conditions": len(group),
                "mean_AP_pct": group["AP"].mean() * 100.0,
                "mean_rPC_pct": group["rPC_AP"].mean() if "rPC_AP" in group else np.nan,
            }
        )

    for model, group in overall_df.groupby("model"):
        rows.append(
            {
                "model": model,
                "corruption": "overall",
                "n_conditions": len(group),
                "mean_AP_pct": group["AP"].mean() * 100.0,
                "mean_rPC_pct": group["rPC_AP"].mean() if "rPC_AP" in group else np.nan,
            }
        )

    pd.DataFrame(rows).round(2).to_csv(
        output_dir / "summary_by_model_corruption.csv", index=False
    )


# ============================================================
# BOOTSTRAP SUMMARIES
# ============================================================

def percentile_ci(values):
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def summarise_bootstrap(overall_df, ap_boot, clean_boot, output_dir):
    """
    ap_boot[(model, corruption, severity)] -> array of B bootstrap APs (0-1)
    clean_boot[model]                      -> array of B clean bootstrap APs (or None)
    """
    ci_cols = {
        "AP_ci_low": [],
        "AP_ci_high": [],
        "rPC_ci_low": [],
        "rPC_ci_high": [],
    }

    rpc_boot = {}

    for row in overall_df.itertuples(index=False):
        key = (row.model, row.corruption, row.severity)
        samples = ap_boot.get(key)

        if samples is None:
            for column in ci_cols.values():
                column.append(np.nan)
            continue

        low, high = percentile_ci(samples)
        ci_cols["AP_ci_low"].append(low * 100.0)
        ci_cols["AP_ci_high"].append(high * 100.0)

        clean = clean_boot.get(row.model)

        if clean is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(clean > 0, samples / clean * 100.0, np.nan)
            rpc_boot[key] = ratio
            low, high = percentile_ci(ratio)
            ci_cols["rPC_ci_low"].append(low)
            ci_cols["rPC_ci_high"].append(high)
        else:
            ci_cols["rPC_ci_low"].append(np.nan)
            ci_cols["rPC_ci_high"].append(np.nan)

    for name, column in ci_cols.items():
        overall_df[name] = column

    if not rpc_boot:
        print(
            "[WARNING] No clean predictions were given, so rPC confidence "
            "intervals and model comparisons were skipped."
        )
        return overall_df

    # ---------- mean rPC per model and corruption, and overall ----------
    mean_boot = {}
    summary_rows = []

    models = sorted({k[0] for k in rpc_boot})
    corruptions = sorted({k[1] for k in rpc_boot})

    for model in models:
        all_keys = [k for k in rpc_boot if k[0] == model]

        for corruption in corruptions + ["overall"]:
            keys = (
                all_keys
                if corruption == "overall"
                else [k for k in all_keys if k[1] == corruption]
            )
            if not keys:
                continue

            samples = np.nanmean(np.stack([rpc_boot[k] for k in keys]), axis=0)
            mean_boot[(model, corruption)] = samples
            low, high = percentile_ci(samples)

            summary_rows.append(
                {
                    "model": model,
                    "corruption": corruption,
                    "n_conditions": len(keys),
                    "mean_rPC_pct": float(np.nanmean(samples)),
                    "rPC_ci_low": low,
                    "rPC_ci_high": high,
                }
            )

    pd.DataFrame(summary_rows).round(2).to_csv(
        output_dir / "bootstrap_summary.csv", index=False
    )

    # ---------- paired model comparisons (overall mean rPC) ----------
    comparison_rows = []

    for i, model_a in enumerate(models):
        for model_b in models[i + 1:]:
            for corruption in corruptions + ["overall"]:
                a = mean_boot.get((model_a, corruption))
                b = mean_boot.get((model_b, corruption))
                if a is None or b is None:
                    continue

                diff = a - b
                low, high = percentile_ci(diff)

                comparison_rows.append(
                    {
                        "model_a": model_a,
                        "model_b": model_b,
                        "corruption": corruption,
                        "mean_rPC_diff_a_minus_b": float(np.nanmean(diff)),
                        "ci_low": low,
                        "ci_high": high,
                        "P(a > b)": float(np.nanmean(diff > 0)),
                        "ci_excludes_zero": bool(low > 0 or high < 0),
                    }
                )

    pd.DataFrame(comparison_rows).round(3).to_csv(
        output_dir / "bootstrap_model_comparison.csv", index=False
    )

    return overall_df


# ============================================================
# SAVE BOOTSTRAP SAMPLES
# ============================================================

def save_bootstrap_samples(output_dir, ap_boot, clean_boot, n_images, seed, n_boot):
    """
    Keep the raw bootstrap values so two runs (e.g. zero-shot and fine-tuned) can be
    compared with paired confidence intervals. Runs that use the same image list,
    seed and number of resamples use identical image resamples.
    """
    arrays = {
        "meta__n_images": np.array(n_images),
        "meta__seed": np.array(seed),
        "meta__n_boot": np.array(n_boot),
    }

    for model, clean in clean_boot.items():
        arrays[f"clean__{model}"] = clean

    for (model, corruption, severity), ap in ap_boot.items():
        arrays[f"ap__{model}__{corruption}__{severity}"] = ap
        clean = clean_boot.get(model)
        if clean is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                arrays[f"rpc__{model}__{corruption}__{severity}"] = np.where(
                    clean > 0, ap / clean * 100.0, np.nan
                )

    np.savez_compressed(Path(output_dir) / "bootstrap_samples.npz", **arrays)


# ============================================================
# MAIN
# ============================================================

def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.clean_predictions and not args.clean_baseline:
        raise SystemExit(
            "Give --clean-predictions (recommended) or --clean-baseline."
        )

    selected_images = read_image_list(args.image_list)
    gt_df = pd.read_csv(args.gt)

    gt_json = output_dir / f"{Path(args.image_list).stem}_coco_gt.json"
    image_to_id = create_coco_gt(gt_df, selected_images, gt_json)

    with quiet():
        coco_gt = COCO(str(gt_json))

    n_images = len(coco_gt.getImgIds())
    print(f"Images in evaluation: {n_images}")

    want_boot = args.bootstrap > 0

    weights = None
    if want_boot:
        rng = np.random.RandomState(args.bootstrap_seed)
        weights = rng.multinomial(
            n_images, np.full(n_images, 1.0 / n_images), size=args.bootstrap
        ).astype(np.float64)
        print(f"Bootstrap: {args.bootstrap} resamples (seed {args.bootstrap_seed})")

    # ---------------- clean reference ----------------
    clean_images = {}
    clean_boot = {}
    clean_class_ap = {}

    if args.clean_predictions:
        clean_df = read_predictions(args.clean_predictions, selected_images, args.models)
        clean_map, clean_images = compute_clean_reference(
            coco_gt, image_to_id, clean_df, want_boot
        )

        reference_rows = []
        for model, metrics in clean_map.items():
            row = {"model": model}
            row.update({m: metrics[m] for m in SCALAR_METRICS})
            row.update({f"AP_{c}": v for c, v in metrics["per_class"].items()})
            reference_rows.append(row)
            clean_class_ap[model] = metrics["per_class"]

        pd.DataFrame(reference_rows).to_csv(
            output_dir / "clean_reference.csv", index=False
        )

        if want_boot:
            for model, per_image in clean_images.items():
                if per_image is None:
                    continue

                clean_boot[model] = bootstrap_ap(per_image, weights)

                full = bootstrap_ap(per_image, np.ones((1, n_images)))[0]
                if abs(full - clean_map[model]["AP"]) > 1e-6:
                    print(
                        f"[WARNING] Bootstrap self-check failed for {model}: "
                        f"{full:.6f} vs COCOeval {clean_map[model]['AP']:.6f}"
                    )
    else:
        clean_map = load_clean_baseline_csv(args.clean_baseline)
        print(
            "[NOTE] Using --clean-baseline. Make sure it was computed on the same "
            "images as --image-list. Per-class rPC and rPC confidence intervals "
            "need --clean-predictions."
        )

    # ---------------- corruption conditions ----------------
    corruptions = args.corruption if args.corruption else CORRUPTIONS
    severities = args.severities

    overall_rows = []
    per_class_rows = []
    ap_boot = {}

    for corruption in corruptions:
        for severity in severities:
            prediction_file = (
                Path(args.predictions_root)
                / corruption
                / f"severity_{severity}"
                / "predictions.csv"
            )

            if not prediction_file.exists():
                print(f"[SKIP] Missing: {prediction_file}")
                continue

            print("\n" + "=" * 40)
            print(f"{corruption.upper()} - severity {severity}")
            print("=" * 40)

            pred_df = read_predictions([prediction_file], selected_images, args.models)

            for model in sorted(pred_df["model"].unique()):
                detections = create_coco_detections(
                    pred_df[pred_df["model"] == model], image_to_id
                )
                print(f"{model}: {len(detections)} target-class detections")

                metrics, class_ap, per_image = evaluate_detections(
                    coco_gt, detections, keep_per_image=want_boot
                )

                row = {"corruption": corruption, "severity": severity, "model": model}
                row.update(metrics)
                row = add_robustness_metrics(row, clean_map)
                overall_rows.append(row)

                for class_name, value in class_ap.items():
                    class_row = {
                        "corruption": corruption,
                        "severity": severity,
                        "model": model,
                        "class_name": class_name,
                        "AP": value,
                    }
                    clean_value = clean_class_ap.get(model, {}).get(class_name)
                    if clean_value is not None:
                        class_row["clean_AP"] = clean_value
                        class_row["rPC_AP"] = safe_ratio(value, clean_value)
                    per_class_rows.append(class_row)

                if want_boot and per_image is not None:
                    ap_boot[(model, corruption, severity)] = bootstrap_ap(
                        per_image, weights
                    )

                print(
                    f"AP={metrics['AP'] * 100:.2f} "
                    f"AP50={metrics['AP50'] * 100:.2f} "
                    f"APs={metrics['AP_small'] * 100:.2f} "
                    f"APm={metrics['AP_medium'] * 100:.2f} "
                    f"APl={metrics['AP_large'] * 100:.2f} "
                    f"rPC={row.get('rPC_AP', float('nan')):.2f}%"
                )

    overall_df = pd.DataFrame(overall_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    if want_boot and not overall_df.empty:
        overall_df = summarise_bootstrap(overall_df, ap_boot, clean_boot, output_dir)

    if want_boot and args.save_bootstrap and ap_boot:
        save_bootstrap_samples(
            output_dir, ap_boot, clean_boot, n_images,
            args.bootstrap_seed, args.bootstrap,
        )
        print(f"Bootstrap samples saved: {output_dir / 'bootstrap_samples.npz'}")

    overall_path = output_dir / "corruption_overall_results.csv"
    per_class_path = output_dir / "corruption_per_class_results.csv"

    overall_df.to_csv(overall_path, index=False)
    per_class_df.to_csv(per_class_path, index=False)

    build_tables(overall_df, output_dir)

    if not overall_df.empty:
        summary = overall_df[
            ["corruption", "severity", "model", "AP", "AP_small", "AP_medium",
             "AP_large", "AP_drop", "rPC_AP"]
        ].copy()
        for column in ["AP", "AP_small", "AP_medium", "AP_large", "AP_drop"]:
            summary[column] *= 100

        print("\n" + "=" * 40)
        print("CORRUPTION ROBUSTNESS SUMMARY")
        print("=" * 40)
        print(summary.round(2).to_string(index=False))

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--gt", required=True, help="Ground-truth CSV of the subset")
    parser.add_argument("--image-list", required=True, help="Image list to evaluate")
    parser.add_argument("--predictions-root", required=True,
                        help="Folder with <corruption>/severity_N/predictions.csv")
    parser.add_argument("--clean-predictions", nargs="+", default=None,
                        help="Clean prediction CSV(s). Clean AP is computed on the same "
                             "images as --image-list (recommended).")
    parser.add_argument("--clean-baseline", default=None,
                        help="Fallback: clean_baseline_overall.csv")
    parser.add_argument("--output-dir", default="results/corruption_evaluation")
    parser.add_argument("--corruption", nargs="*", default=None,
                        help="Only these corruptions, e.g. --corruption rain low_light")
    parser.add_argument("--severities", nargs="+", type=int, default=DEFAULT_SEVERITIES)
    parser.add_argument("--models", nargs="+", default=None,
                        help="Only these model names (as written in the model column)")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="Number of image-level bootstrap resamples (0 = off, "
                             "200-1000 for the paper)")
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--save-bootstrap", action="store_true",
                        help="Also save the raw bootstrap values (bootstrap_samples.npz) "
                             "for paired comparisons between runs")

    main(parser.parse_args())