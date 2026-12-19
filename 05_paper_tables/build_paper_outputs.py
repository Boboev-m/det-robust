"""
build_paper_outputs.py

One run that produces every table and figure for the paper from the frozen results.

Inputs (defaults match the folder names used so far)
  --finetuned-dir  results/eval_final                  corruption_overall_results.csv, bootstrap_summary.csv,
                                                       corruption_per_class_results.csv
  --zeroshot-dir   results/eval_all_daytime_zeroshot   corruption_overall_results.csv
  --effect-dir     results/finetune_effect_final       finetune_effect_clean.csv, finetune_effect_summary.csv
  --dawn-dir       results/dawn_final                  dawn_results.csv, dawn_finetune_effect.csv, dawn_per_class.csv

Outputs (in --output-dir): tables as .csv and .tex, figures as .png (300 dpi) and .pdf.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["yolov8n", "rtdetr-l", "faster_rcnn", "retinanet"]
LABEL = {"yolov8n": "YOLOv8n", "rtdetr-l": "RT-DETR-L", "faster_rcnn": "Faster R-CNN", "retinanet": "RetinaNet"}
COLOR = {"yolov8n": "#0072B2", "rtdetr-l": "#D55E00", "faster_rcnn": "#009E73", "retinanet": "#CC79A7"}
CORR = ["fog", "rain", "low_light", "motion_blur", "defocus_blur", "gaussian_noise"]
CLABEL = {"fog": "Fog", "rain": "Rain", "low_light": "Low light", "motion_blur": "Motion blur",
          "defocus_blur": "Defocus blur", "gaussian_noise": "Gaussian noise"}
CLASS_ORDER = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 120,
})


def ci_str(value, low, high, digits=1):
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def write_table(df, out, name, caption=""):
    """CSV plus a bare LaTeX tabular (no float): the paper wraps it with its own caption."""
    df.to_csv(out / f"{name}.csv", index=False)
    cols = "l" + "c" * (len(df.columns) - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(esc(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_fig(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main(a):
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ft_dir, zs_dir = Path(a.finetuned_dir), Path(a.zeroshot_dir)
    eff_dir, dawn_dir = Path(a.effect_dir), Path(a.dawn_dir)

    ft = pd.read_csv(ft_dir / "corruption_overall_results.csv")
    zs = pd.read_csv(zs_dir / "corruption_overall_results.csv")
    boot = pd.read_csv(ft_dir / "bootstrap_summary.csv")
    clean_eff = pd.read_csv(eff_dir / "finetune_effect_clean.csv").set_index("model")
    eff = pd.read_csv(eff_dir / "finetune_effect_summary.csv")

    # ---------------- Table 0: clean AP, zero-shot versus fine-tuned ----------------
    ref = pd.read_csv(ft_dir / "clean_reference.csv").set_index("model")
    rows = []
    for m in MODELS:
        c = clean_eff.loc[m]
        rows.append({"Model": LABEL[m],
                     "Zero-shot AP": f"{c['clean_AP_zeroshot']:.1f}",
                     "Fine-tuned AP": f"{c['clean_AP_finetuned']:.1f}",
                     "Gain [95% CI]": ci_str(c["clean_gain"], c["ci_low"], c["ci_high"]),
                     "FT AP (S)": f"{ref.loc[m, 'AP_small'] * 100:.1f}",
                     "FT AP (M)": f"{ref.loc[m, 'AP_medium'] * 100:.1f}",
                     "FT AP (L)": f"{ref.loc[m, 'AP_large'] * 100:.1f}"})
    write_table(pd.DataFrame(rows), out, "table0_clean")

    # ---------------- Table 1: fine-tuned models, clean AP and mean rPC per corruption ----------------
    rows = []
    for m in MODELS:
        r = {"Model": LABEL[m], "Clean AP": f"{clean_eff.loc[m, 'clean_AP_finetuned']:.1f}"}
        for c in CORR + ["overall"]:
            b = boot[(boot["model"] == m) & (boot["corruption"] == c)]
            sub = ft[ft["model"] == m] if c == "overall" else ft[(ft["model"] == m) & (ft["corruption"] == c)]
            point = sub["rPC_AP"].mean()  # exact value from the full-sample evaluation
            r["Overall" if c == "overall" else CLABEL[c]] = (
                ci_str(point, b.iloc[0]["rPC_ci_low"], b.iloc[0]["rPC_ci_high"]) if len(b) else f"{point:.1f}")
        rows.append(r)
    write_table(pd.DataFrame(rows), out, "table1_finetuned_rpc",
                "Fine-tuned detectors: clean AP (%) and mean rPC (%) per corruption, averaged over five severities (95% bootstrap CI).")

    # ---------------- Table 2: fine-tuning effect on clean AP and mean AP / rPC ----------------
    rows = []
    for m in MODELS:
        c = clean_eff.loc[m]
        r = {"Model": LABEL[m], "Clean AP gain": ci_str(c["clean_gain"], c["ci_low"], c["ci_high"])}
        for kind in ("AP", "rPC"):
            e = eff[(eff["model"] == m) & (eff["corruption"] == "overall")].iloc[0]
            r[f"Mean {kind} change (all 30)"] = ci_str(
                e[f"mean_{kind}_diff"], e[f"mean_{kind}_ci_low"], e[f"mean_{kind}_ci_high"])
        rows.append(r)
    write_table(pd.DataFrame(rows), out, "table2_finetune_effect",
                "Effect of BDD100K fine-tuning (fine-tuned minus zero-shot), paired 95% bootstrap CI. AP in points, rPC in percentage points.")

    rows = []
    for m in MODELS:
        r = {"Model": LABEL[m]}
        for c in CORR:
            e = eff[(eff["model"] == m) & (eff["corruption"] == c)].iloc[0]
            r[CLABEL[c]] = ci_str(e["mean_rPC_diff"], e["mean_rPC_ci_low"], e["mean_rPC_ci_high"])
        rows.append(r)
    write_table(pd.DataFrame(rows), out, "table3_rpc_change_by_corruption",
                "Change in mean rPC (percentage points) from fine-tuning, per corruption (paired 95% CI).")

    # ---------------- Table 4/5: DAWN ----------------
    dres = pd.read_csv(dawn_dir / "dawn_results.csv")
    deff = pd.read_csv(dawn_dir / "dawn_finetune_effect.csv")
    rows = []
    for m in MODELS:
        r = {"Model": LABEL[m]}
        for g in ["all", "fog", "rain", "sand", "snow"]:
            e = deff[(deff["model"] == m) & (deff["group"] == g)].iloc[0]
            r["Overall" if g == "all" else g.capitalize()] = (
                f"{e['AP_zeroshot']:.1f} / {e['AP_finetuned']:.1f} ({e['AP_diff']:+.1f}{'*' if e['ci_excludes_zero'] else ''})")
        rows.append(r)
    write_table(pd.DataFrame(rows), out, "table4_dawn",
                "DAWN AP (%), zero-shot / fine-tuned (difference). * = 95% paired bootstrap CI excludes zero.")

    pcls = pd.read_csv(dawn_dir / "dawn_per_class.csv")
    pcls = pcls[pcls["group"] == "all"].pivot_table(index=["model", "class"], columns="setting", values="AP")
    rows = []
    for c in CLASS_ORDER:
        r = {"Class": c}
        for m in MODELS:
            z, f = pcls.loc[(m, c), "zeroshot"], pcls.loc[(m, c), "finetuned"]
            r[LABEL[m]] = f"{z:.1f} / {f:.1f} ({f - z:+.1f})"
        rows.append(r)
    write_table(pd.DataFrame(rows), out, "table5_dawn_per_class",
                "DAWN per-class AP (%), zero-shot / fine-tuned (difference), all weather conditions.")

    # ---------------- Table 6: BDD100K per-class mean rPC (fine-tuned) ----------------
    pc_path = ft_dir / "corruption_per_class_results.csv"
    if pc_path.exists():
        pc = pd.read_csv(pc_path)
        if "rPC_AP" in pc.columns:
            t = pc.groupby(["model", "class_name"])["rPC_AP"].mean().unstack("class_name")
            classes = [c for c in CLASS_ORDER + ["traffic light"] if c in t.columns]
            rows = [{"Model": LABEL[m], **{c: f"{t.loc[m, c]:.1f}" for c in classes}} for m in MODELS if m in t.index]
            write_table(pd.DataFrame(rows), out, "table6_bdd_per_class_rpc",
                        "Fine-tuned detectors: mean rPC (%) per class over all 30 corruption conditions.")


    # ---------------- Table 7: mean AP over severities, zero-shot / fine-tuned ----------------
    rows = []
    for m in MODELS:
        r = {"Model": LABEL[m]}
        for c in CORR + ["overall"]:
            e = eff[(eff["model"] == m) & (eff["corruption"] == c)].iloc[0]
            r["Overall" if c == "overall" else CLABEL[c]] = f"{e['mean_AP_zeroshot']:.1f} / {e['mean_AP_finetuned']:.1f}"
        rows.append(r)
    write_table(pd.DataFrame(rows), out, "table7_mean_ap")

    # ---------------- Table 8: object-scale retention (fine-tuned) ----------------
    t = ft.copy()
    rows = []
    for c in CORR:
        sub = t[t["corruption"] == c]
        sub5 = sub[sub["severity"] == 5]
        rows.append({"Corruption": CLABEL[c],
                     "Small (all)": f"{sub['rPC_AP_small'].mean():.1f}",
                     "Medium (all)": f"{sub['rPC_AP_medium'].mean():.1f}",
                     "Large (all)": f"{sub['rPC_AP_large'].mean():.1f}",
                     "Small (S5)": f"{sub5['rPC_AP_small'].mean():.1f}",
                     "Medium (S5)": f"{sub5['rPC_AP_medium'].mean():.1f}",
                     "Large (S5)": f"{sub5['rPC_AP_large'].mean():.1f}"})
    write_table(pd.DataFrame(rows), out, "table8_scale_rpc")

    # ---------------- Figure 1: AP versus severity ----------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for ax, c in zip(axes.ravel(), CORR):
        for m in MODELS:
            f = ft[(ft["model"] == m) & (ft["corruption"] == c)].sort_values("severity")
            z = zs[(zs["model"] == m) & (zs["corruption"] == c)].sort_values("severity")
            x = [0] + list(f["severity"])
            ax.plot(x, [clean_eff.loc[m, "clean_AP_finetuned"]] + list(f["AP"] * 100), color=COLOR[m], lw=2, marker="o", ms=4)
            if "AP_ci_low" in f:
                ax.fill_between(f["severity"], f["AP_ci_low"], f["AP_ci_high"], color=COLOR[m], alpha=0.15, lw=0)
            ax.plot([0] + list(z["severity"]), [clean_eff.loc[m, "clean_AP_zeroshot"]] + list(z["AP"] * 100),
                    color=COLOR[m], lw=1.6, ls="--", marker="s", ms=3, alpha=0.8)
        ax.set_title(CLABEL[c])
        ax.set_xticks(range(0, 6))
        ax.set_xticklabels(["clean", "1", "2", "3", "4", "5"])
        ax.grid(alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel("AP (%)")
    for ax in axes[1]:
        ax.set_xlabel("Severity")
    handles = [plt.Line2D([], [], color=COLOR[m], lw=2, label=LABEL[m]) for m in MODELS]
    handles += [plt.Line2D([], [], color="k", lw=2, label="fine-tuned"),
                plt.Line2D([], [], color="k", lw=1.6, ls="--", label="zero-shot")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_fig(fig, out, "fig1_ap_vs_severity")

    # ---------------- Figure 2: change in rPC from fine-tuning (heatmap) ----------------
    mat = np.full((len(MODELS), len(CORR)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, m in enumerate(MODELS):
        for j, c in enumerate(CORR):
            e = eff[(eff["model"] == m) & (eff["corruption"] == c)].iloc[0]
            mat[i, j], sig[i, j] = e["mean_rPC_diff"], bool(e["mean_rPC_ci_excludes_zero"])
    lim = np.nanmax(np.abs(mat))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(MODELS)):
        for j in range(len(CORR)):
            ax.text(j, i, f"{mat[i, j]:+.1f}{'*' if sig[i, j] else ''}", ha="center", va="center",
                    fontsize=12, color="white" if abs(mat[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(len(CORR)))
    ax.set_xticklabels([CLABEL[c] for c in CORR], rotation=20, ha="right")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([LABEL[m] for m in MODELS])
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("Change in mean rPC (points)")
    ax.set_title("Fine-tuned minus zero-shot (* = 95% CI excludes zero)")
    save_fig(fig, out, "fig2_rpc_change_heatmap")

    # ---------------- Figure 3: DAWN zero-shot versus fine-tuned ----------------
    d = dres[dres["group"] == "all"].set_index(["setting", "model"])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.38
    for k, (setting, hatch) in enumerate([("zeroshot", ""), ("finetuned", "//")]):
        vals = [d.loc[(setting, m), "AP"] for m in MODELS]
        err = [[max(0.0, d.loc[(setting, m), "AP"] - d.loc[(setting, m), "AP_ci_low"]) for m in MODELS],
               [max(0.0, d.loc[(setting, m), "AP_ci_high"] - d.loc[(setting, m), "AP"]) for m in MODELS]]
        ax.bar(np.arange(len(MODELS)) + (k - 0.5) * w, vals, w, yerr=err, capsize=3,
               color=[COLOR[m] for m in MODELS], hatch=hatch, edgecolor="white" if not hatch else "black",
               alpha=1.0 if k == 0 else 0.65, linewidth=0.8)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([LABEL[m] for m in MODELS])
    ax.set_ylabel("AP on DAWN (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#888", ec="white", label="zero-shot (COCO)"),
                       plt.Rectangle((0, 0), 1, 1, fc="#bbb", ec="black", hatch="//", label="fine-tuned (BDD100K)")],
              frameon=False)
    save_fig(fig, out, "fig3_dawn_zeroshot_vs_finetuned")

    # ---------------- Figure 4: DAWN per-class change ----------------
    mat = np.array([[pcls.loc[(m, c), "finetuned"] - pcls.loc[(m, c), "zeroshot"] for c in CLASS_ORDER] for m in MODELS])
    lim = np.abs(mat).max()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(MODELS)):
        for j in range(len(CLASS_ORDER)):
            ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=12,
                    color="white" if abs(mat[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([LABEL[m] for m in MODELS])
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03).set_label("AP change (points)")
    ax.set_title("DAWN: fine-tuned minus zero-shot AP, per class")
    save_fig(fig, out, "fig4_dawn_per_class_change")

    print(f"Wrote tables and figures to {out}")
    for p in sorted(out.iterdir()):
        print("  ", p.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--finetuned-dir", default="results/eval_final")
    p.add_argument("--zeroshot-dir", default="results/eval_all_daytime_zeroshot")
    p.add_argument("--effect-dir", default="results/finetune_effect_final")
    p.add_argument("--dawn-dir", default="results/dawn_final")
    p.add_argument("--output-dir", default="paper_outputs")
    main(p.parse_args())
