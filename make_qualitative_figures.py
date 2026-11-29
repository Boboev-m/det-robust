"""
make_qualitative_figures.py

Qualitative figures for the paper: ground truth vs zero-shot vs fine-tuned detections of ONE model,
(a) on a BDD100K test image under chosen conditions (clean / corruption:severity), and
(b) on a DAWN image.

Only needs pandas, numpy, matplotlib (Pillow comes with matplotlib).

Image choice: pass --image to fix it, otherwise the script picks the image whose
(zero-shot recall - fine-tuned recall) is closest to the AVERAGE difference over all candidate
images (a typical case, not a cherry-picked best/worst case). Use --select worst to see the
largest degradation instead; then say so in the caption. Recall = fraction of GT boxes matched
by a prediction of the same class with IoU >= 0.5 and confidence >= --conf.

Example (PowerShell, from D:\\Personal_User\\Documents\\VSCode\\paper1v1.1):

python make_qualitative_figures.py `
  --model rtdetr-l --conf 0.5 `
  --bdd-gt ..\\paper1_robustness\\data\\bdd100k_main_daytime_1250_gt.csv `
  --bdd-clean-images <folder with the clean BDD100K val images> `
  --bdd-corrupt-roots ..\\paper1_robustness\\data\\corruptions_main data\\corruptions_new `
  --bdd-ft-pred-root results\\corruptions_final `
  --bdd-zs-pred-root results\\corruptions_zeroshot_new `
  --bdd-conditions clean fog:3 gaussian_noise:3 `
  --dawn-gt ..\\paper1_robustness\\data\\dawn_gt.csv `
  --dawn-images ..\\paper1_robustness\\data\\dawn_eval\\images `
  --dawn-zs-pred results\\dawn_v2_pred\\zeroshot.csv `
  --dawn-ft-pred results\\dawn_v2_pred\\finetuned_main.csv results\\dawn_v2_pred\\finetuned_faster_v2.csv `
  --output-dir paper\\figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image

CLASS_COLORS = {
    "person": "#1b9e77", "bicycle": "#e6ab02", "car": "#d95f02", "motorcycle": "#7570b3",
    "bus": "#e7298a", "truck": "#8c564b", "traffic light": "#1f78b4",
}
CORR_NAMES = {
    "clean": "Clean", "fog": "Fog", "rain": "Rain", "low_light": "Low light",
    "motion_blur": "Motion blur", "defocus_blur": "Defocus blur", "gaussian_noise": "Gaussian noise",
}


def stem(n):
    return Path(str(n)).stem.lower()


def load_preds(paths, model):
    frames = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d["model"] == model]
        if len(d):
            frames.append(d)
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    d["stem"] = d["image"].map(stem)
    return d


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def recall(gt_img, pred_img, conf):
    """Fraction of GT boxes matched by a same-class prediction (IoU>=0.5, score>=conf), greedy."""
    if len(gt_img) == 0:
        return np.nan
    if pred_img is None or len(pred_img) == 0:
        return 0.0
    pred_img = pred_img[pred_img["confidence"] >= conf].sort_values("confidence", ascending=False)
    used = set()
    hit = 0
    for g in gt_img.itertuples(index=False):
        best, bj = 0.0, None
        for j, p in enumerate(pred_img.itertuples(index=False)):
            if j in used or p.class_name != g.class_name:
                continue
            v = iou((g.x1, g.y1, g.x2, g.y2), (p.x1, p.y1, p.x2, p.y2))
            if v > best:
                best, bj = v, j
        if bj is not None and best >= 0.5:
            used.add(bj)
            hit += 1
    return hit / len(gt_img)


def choose_image(gt, zs, ft, conf, select, candidates):
    rows = []
    for s in candidates:
        g = gt[gt["stem"] == s]
        rz = recall(g, zs[zs["stem"] == s] if zs is not None else None, conf)
        rf = recall(g, ft[ft["stem"] == s] if ft is not None else None, conf)
        rows.append((s, rz - rf, rz, rf))
    df = pd.DataFrame(rows, columns=["stem", "diff", "rz", "rf"]).dropna()
    if df.empty:
        raise SystemExit("no candidate images")
    if select == "worst":
        r = df.sort_values("diff", ascending=False).iloc[0]
    else:
        r = df.iloc[(df["diff"] - df["diff"].mean()).abs().argsort().iloc[0]]
    print(f"  chosen {r.stem}: recall zero-shot {r.rz:.2f}, fine-tuned {r.rf:.2f} "
          f"(mean diff over {len(df)} candidates {df['diff'].mean():+.3f})")
    return r.stem


def find_image(stem_, roots, sub=None):
    for r in roots:
        base = Path(r) / sub if sub else Path(r)
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and stem(p.name) == stem_:
                return p
    return None


def draw(ax, img, boxes, conf=None, title=None, classes=None):
    ax.imshow(img)
    ax.set_axis_off()
    n = 0
    for b in boxes.itertuples(index=False):
        if classes is not None and b.class_name not in classes:
            continue
        if conf is not None and b.confidence < conf:
            continue
        c = CLASS_COLORS.get(b.class_name, "#888888")
        ax.add_patch(patches.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1,
                                       fill=False, edgecolor=c, linewidth=1.3))
        n += 1
    if title:
        ax.set_title(f"{title} ({n})", fontsize=8)


def legend(fig, classes):
    hs = [patches.Patch(edgecolor=CLASS_COLORS[c], facecolor="none", label=c) for c in classes]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=7, frameon=False)


def parse_cond(c):
    if c == "clean":
        return "clean", 0
    name, sev = c.split(":")
    return name, int(sev)


def bdd_figure(a):
    gt = pd.read_csv(a.bdd_gt)
    gt["stem"] = gt["image"].map(stem)
    conds = [parse_cond(c) for c in a.bdd_conditions]
    classes = list(CLASS_COLORS)

    def preds(root_or_csvs, corr, sev, ft):
        if corr == "clean":
            csvs = a.bdd_ft_clean_pred if ft else a.bdd_zs_clean_pred
            return load_preds(csvs or [], a.model)
        return load_preds([Path(root_or_csvs) / corr / f"severity_{sev}" / "predictions.csv"], a.model)

    P = {}
    for corr, sev in conds:
        P[(corr, sev)] = (preds(a.bdd_zs_pred_root, corr, sev, False), preds(a.bdd_ft_pred_root, corr, sev, True))
        if P[(corr, sev)][0] is None or P[(corr, sev)][1] is None:
            print(f"  note: missing predictions for {corr}:{sev} (zero-shot or fine-tuned); that row is skipped")
    conds = [c for c in conds if P[c][0] is not None and P[c][1] is not None]
    if not conds:
        raise SystemExit("no BDD condition has both zero-shot and fine-tuned predictions")

    if a.bdd_image:
        s = stem(a.bdd_image)
    else:
        n = gt.groupby("stem").size()
        ncls = gt.groupby("stem")["class_name"].nunique()
        cand = [x for x in n.index if 8 <= n[x] <= 25 and ncls[x] >= 3
                and (gt[gt["stem"] == x]["class_name"] == "person").sum() >= 2]
        ref = [c for c in conds if c[0] != "clean"] or conds
        key = ref[-1]
        print(f"BDD: selecting image by condition {key}")
        s = choose_image(gt, P[key][0], P[key][1], a.conf, a.select, cand)

    g = gt[gt["stem"] == s]
    fig, axes = plt.subplots(len(conds), 3, figsize=(10, 2.1 * len(conds) + 0.5))
    axes = np.atleast_2d(axes)
    for i, (corr, sev) in enumerate(conds):
        if corr == "clean":
            path = find_image(s, a.bdd_clean_images and [a.bdd_clean_images])
        else:
            path = find_image(s, a.bdd_corrupt_roots, f"{corr}/severity_{sev}")
        if path is None:
            raise SystemExit(f"image {s} not found for condition {corr}:{sev}")
        img = Image.open(path).convert("RGB")
        zs, ft = P[(corr, sev)]
        label = CORR_NAMES[corr] + (f", severity {sev}" if sev else "")
        draw(axes[i, 0], img, g, title=f"Ground truth" if i == 0 else None, classes=classes)
        draw(axes[i, 1], img, zs[zs["stem"] == s], a.conf, "Zero-shot" if i == 0 else None, classes)
        draw(axes[i, 2], img, ft[ft["stem"] == s], a.conf, "Fine-tuned" if i == 0 else None, classes)
        axes[i, 0].text(-0.02, 0.5, label, transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
    legend(fig, classes)
    fig.tight_layout(rect=(0.02, 0.05, 1, 1))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig5_qualitative_bdd.{ext}", dpi=250 if ext == "png" else None)
    plt.close(fig)
    print(f"BDD figure written (image {s}, model {a.model}, score >= {a.conf}); counts in panel titles are for the top row only")


def dawn_figure(a):
    gt = pd.read_csv(a.dawn_gt)
    gt["stem"] = gt["image"].map(stem)
    shared = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
    gt = gt[gt["class_name"].isin(shared)]
    zs = load_preds([a.dawn_zs_pred], a.model)
    ft = load_preds(a.dawn_ft_pred, a.model)
    if zs is None or ft is None:
        raise SystemExit(f"no DAWN predictions for model {a.model}")
    zs = zs[zs["class_name"].isin(shared)]
    ft = ft[ft["class_name"].isin(shared)]
    if a.dawn_image:
        s = stem(a.dawn_image)
    else:
        w = gt.groupby("stem")["class_name"].agg(set)
        n = gt.groupby("stem").size()
        cand = [x for x in w.index if 3 <= n[x] <= 20 and "person" in w[x]
                and (w[x] & {"motorcycle", "bicycle"})]
        if not cand:
            cand = [x for x in w.index if 3 <= n[x] <= 20]
        print("DAWN: selecting image")
        s = choose_image(gt, zs, ft, a.conf, a.select, cand)
    path = find_image(s, [a.dawn_images])
    if path is None:
        raise SystemExit(f"DAWN image {s} not found in {a.dawn_images}")
    img = Image.open(path).convert("RGB")
    g = gt[gt["stem"] == s]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
    draw(axes[0], img, g, title="Ground truth", classes=shared)
    draw(axes[1], img, zs[zs["stem"] == s], a.conf, "Zero-shot", shared)
    draw(axes[2], img, ft[ft["stem"] == s], a.conf, "Fine-tuned", shared)
    legend(fig, shared)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig6_qualitative_dawn.{ext}", dpi=250 if ext == "png" else None)
    plt.close(fig)
    print(f"DAWN figure written (image {s}, model {a.model}, score >= {a.conf})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="rtdetr-l")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--select", choices=["typical", "worst"], default="typical")
    p.add_argument("--output-dir", default="paper/figures")
    p.add_argument("--bdd-gt")
    p.add_argument("--bdd-clean-images")
    p.add_argument("--bdd-corrupt-roots", nargs="+", default=[])
    p.add_argument("--bdd-ft-pred-root")
    p.add_argument("--bdd-zs-pred-root")
    p.add_argument("--bdd-ft-clean-pred", nargs="*", default=None)
    p.add_argument("--bdd-zs-clean-pred", nargs="*", default=None)
    p.add_argument("--bdd-conditions", nargs="+", default=["fog:3", "gaussian_noise:3"])
    p.add_argument("--bdd-image", default=None)
    p.add_argument("--dawn-gt")
    p.add_argument("--dawn-images")
    p.add_argument("--dawn-zs-pred")
    p.add_argument("--dawn-ft-pred", nargs="+")
    p.add_argument("--dawn-image", default=None)
    a = p.parse_args()
    if a.bdd_gt:
        bdd_figure(a)
    if a.dawn_gt:
        dawn_figure(a)
