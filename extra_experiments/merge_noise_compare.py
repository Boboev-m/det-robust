"""Build a predictions root holding BOTH the paper's baseline fine-tuned Faster R-CNN
(model name 'faster_rcnn') and the noise-augmented one ('faster_rcnn_noise'), so that
evaluate_corruption_results.py can give paired bootstrap intervals between them.
Only the rows of --model are used; the noise-augmented one is renamed <model>_noise."""
import argparse
from pathlib import Path
import csv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-root", required=True)    # ...\results\corruptions_final
    ap.add_argument("--noise-root", required=True)       # ...\results\noise_s42
    ap.add_argument("--baseline-clean", required=True)   # combined clean_predictions.csv
    ap.add_argument("--noise-clean", required=True)      # noise_s42\faster_rcnn_clean_predictions.csv
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--model", default="faster_rcnn", help="faster_rcnn or retinanet")
    ap.add_argument("--corruptions", nargs="+",
        default=["fog","motion_blur","defocus_blur","gaussian_noise","rain","low_light",
                 "shot_noise","impulse_noise","speckle_noise"])
    a = ap.parse_args()
    out = Path(a.output_root); out.mkdir(parents=True, exist_ok=True)

    def rows(path, keep_model, new_model):
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if row["model"] == keep_model:
                    row["model"] = new_model
                    yield row, r.fieldnames

    def write(dst, parts):
        dst.parent.mkdir(parents=True, exist_ok=True)
        n = 0; fields = None
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = None
            for gen in parts:
                for row, fn in gen:
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
                    w.writerow(row); n += 1
        return n

    n = write(out/"clean_predictions.csv",
              [rows(a.baseline_clean,a.model,a.model),
               rows(a.noise_clean,a.model,a.model+"_noise")])
    print("clean", n)
    for c in a.corruptions:
        for s in range(1,6):
            b = Path(a.baseline_root)/c/f"severity_{s}"/"predictions.csv"
            z = Path(a.noise_root)/c/f"severity_{s}"/"predictions.csv"
            parts = []
            if b.exists(): parts.append(rows(b,a.model,a.model))
            if z.exists(): parts.append(rows(z,a.model,a.model+"_noise"))
            if len(parts) == 0: continue
            if len(parts) == 1:
                print("  only one side for", c, s, "(baseline for shot/impulse/speckle is missing: run it too)")
            n = write(out/c/f"severity_{s}"/"predictions.csv", parts)
        print(c, "done")
if __name__ == "__main__":
    main()