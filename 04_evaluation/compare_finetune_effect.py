"""
compare_finetune_effect.py

Paired comparison of fine-tuned versus zero-shot detectors, with bootstrap confidence
intervals. It needs the bootstrap_samples.npz files written by
evaluate_corruption_results.py --bootstrap N --save-bootstrap for BOTH runs, made with
the same image list, seed and number of resamples (so the image resamples are identical
and the differences are paired).

Outputs (in --output-dir):
  finetune_effect_clean.csv        clean AP: zero-shot, fine-tuned, gain (+ CI)
  finetune_effect_summary.csv      per model and corruption (and "overall" over all
                                   conditions): mean AP and mean rPC, zero-shot vs
                                   fine-tuned, difference (+ CI)
  finetune_effect_by_severity.csv  the same, one row per severity

All AP values are in percent. Differences are fine-tuned minus zero-shot.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = re.compile(
    r"^(ap|rpc)__(.+?)__"
    r"(fog|rain|motion_blur|defocus_blur|gaussian_noise|low_light)__(\d+)$"
)


def load_samples(directory):
    path = Path(directory) / "bootstrap_samples.npz"
    if not path.exists():
        sys.exit(f"Missing {path}. Run evaluate_corruption_results.py with "
                 f"--bootstrap N --save-bootstrap first.")

    z = np.load(path)
    meta = {k: int(z[f"meta__{k}"]) for k in ("n_images", "seed", "n_boot")}

    cond = {}   # (kind, model, corruption, severity) -> array
    clean = {}  # model -> array

    for name in z.files:
        if name.startswith("clean__"):
            clean[name[len("clean__"):]] = z[name]
            continue
        m = KEY.match(name)
        if m:
            kind, model, corruption, severity = m.groups()
            cond[(kind, model, corruption, int(severity))] = z[name]

    return meta, cond, clean


def ci(values):
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def load_points(directory):
    """Point estimates from the full-sample COCOeval run (not bootstrap means)."""
    directory = Path(directory)
    overall = pd.read_csv(directory / "corruption_overall_results.csv")
    clean = pd.read_csv(directory / "clean_reference.csv").set_index("model")["AP"] * 100.0
    pts = {}
    for r in overall.itertuples(index=False):
        pts[("ap", r.model, r.corruption, int(r.severity))] = r.AP * 100.0
        pts[("rpc", r.model, r.corruption, int(r.severity))] = r.rPC_AP
    return pts, clean.to_dict()


def describe(diff, point=None):
    low, high = ci(diff)
    return {
        "diff": float(np.nanmean(diff)) if point is None else float(point),
        "ci_low": low,
        "ci_high": high,
        "P(ft>zs)": float(np.nanmean(diff > 0)),
        "ci_excludes_zero": bool(low > 0 or high < 0),
    }


def stack_mean(cond, kind, model, corruption, severities):
    arrays = [cond[(kind, model, corruption, s)] for s in severities]
    return np.nanmean(np.stack(arrays), axis=0)


def main(args):
    meta_ft, cond_ft, clean_ft = load_samples(args.finetuned_dir)
    meta_zs, cond_zs, clean_zs = load_samples(args.zeroshot_dir)

    if meta_ft != meta_zs:
        sys.exit(f"The two runs used different settings, so they are not paired:\n"
                 f"  fine-tuned: {meta_ft}\n  zero-shot:  {meta_zs}\n"
                 f"Rerun both with the same image list, --bootstrap and --bootstrap-seed.")

    pt_ft, clean_pt_ft = load_points(args.finetuned_dir)
    pt_zs, clean_pt_zs = load_points(args.zeroshot_dir)

    models = sorted(set(clean_ft) & set(clean_zs))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- clean AP ----------------
    clean_rows = []
    for model in models:
        zs = clean_zs[model] * 100.0
        ft = clean_ft[model] * 100.0
        row = {"model": model,
               "clean_AP_zeroshot": clean_pt_zs[model],
               "clean_AP_finetuned": clean_pt_ft[model]}
        d = describe(ft - zs, clean_pt_ft[model] - clean_pt_zs[model])
        row.update({"clean_gain": d["diff"], "ci_low": d["ci_low"],
                    "ci_high": d["ci_high"], "ci_excludes_zero": d["ci_excludes_zero"]})
        clean_rows.append(row)
    clean_df = pd.DataFrame(clean_rows).round(2)
    clean_df.to_csv(out / "finetune_effect_clean.csv", index=False)

    # ---------------- per condition and summaries ----------------
    summary_rows, severity_rows = [], []

    for model in models:
        corruptions = sorted({c for (k, m, c, s) in cond_ft if m == model}
                             & {c for (k, m, c, s) in cond_zs if m == model})
        all_keys = []

        for corruption in corruptions:
            sev = sorted({s for (k, m, c, s) in cond_ft if m == model and c == corruption}
                         & {s for (k, m, c, s) in cond_zs if m == model and c == corruption})

            for s in sev:
                row = {"model": model, "corruption": corruption, "severity": s}
                for kind, scale in (("ap", 100.0), ("rpc", 1.0)):
                    a = cond_zs[(kind, model, corruption, s)] * scale
                    b = cond_ft[(kind, model, corruption, s)] * scale
                    pz = pt_zs[(kind, model, corruption, s)]
                    pf = pt_ft[(kind, model, corruption, s)]
                    d = describe(b - a, pf - pz)
                    name = "AP" if kind == "ap" else "rPC"
                    row[f"{name}_zeroshot"] = pz
                    row[f"{name}_finetuned"] = pf
                    row[f"{name}_diff"] = d["diff"]
                    row[f"{name}_ci_low"] = d["ci_low"]
                    row[f"{name}_ci_high"] = d["ci_high"]
                    row[f"{name}_ci_excludes_zero"] = d["ci_excludes_zero"]
                severity_rows.append(row)
                all_keys.append((corruption, s))

        groups = {c: [(c, s) for (cc, s) in all_keys if cc == c] for c in corruptions}
        groups["overall"] = all_keys

        for name, keys in groups.items():
            if not keys:
                continue
            row = {"model": model, "corruption": name, "n_conditions": len(keys)}
            for kind, scale, label in (("ap", 100.0, "AP"), ("rpc", 1.0, "rPC")):
                zs = np.nanmean(np.stack([cond_zs[(kind, model, c, s)] * scale for c, s in keys]), axis=0)
                ft = np.nanmean(np.stack([cond_ft[(kind, model, c, s)] * scale for c, s in keys]), axis=0)
                pz = float(np.mean([pt_zs[(kind, model, c, s)] for c, s in keys]))
                pf = float(np.mean([pt_ft[(kind, model, c, s)] for c, s in keys]))
                d = describe(ft - zs, pf - pz)
                row[f"mean_{label}_zeroshot"] = pz
                row[f"mean_{label}_finetuned"] = pf
                row[f"mean_{label}_diff"] = d["diff"]
                row[f"mean_{label}_ci_low"] = d["ci_low"]
                row[f"mean_{label}_ci_high"] = d["ci_high"]
                row[f"mean_{label}_ci_excludes_zero"] = d["ci_excludes_zero"]
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).round(2)
    by_sev = pd.DataFrame(severity_rows).round(2)
    summary.to_csv(out / "finetune_effect_summary.csv", index=False)
    by_sev.to_csv(out / "finetune_effect_by_severity.csv", index=False)

    print("\nCLEAN AP (percent)")
    print(clean_df.to_string(index=False))

    show = summary[["model", "corruption", "mean_AP_diff", "mean_AP_ci_low", "mean_AP_ci_high",
                    "mean_rPC_diff", "mean_rPC_ci_low", "mean_rPC_ci_high"]]
    print("\nFINE-TUNED MINUS ZERO-SHOT (mean over severities, 95% CI)")
    print(show.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned-dir", required=True,
                        help="Folder with the fine-tuned run's bootstrap_samples.npz")
    parser.add_argument("--zeroshot-dir", required=True,
                        help="Folder with the zero-shot run's bootstrap_samples.npz")
    parser.add_argument("--output-dir", default="results/finetune_effect")
    main(parser.parse_args())