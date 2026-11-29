"""
replace_model_predictions.py

Builds a new predictions folder in which one model's rows are replaced by a newer run.
Nothing in the source folders is modified.

  --base-root   existing layout <corruption>/severity_N/predictions.csv (all four models)
  --new-root    same layout, containing only the new model's predictions
  --model       model name in the "model" column (e.g. retinanet)
  --output-root new folder to write
"""
import argparse
from pathlib import Path

import pandas as pd


def main(a):
    base, new, out = Path(a.base_root), Path(a.new_root), Path(a.output_root)
    done = missing = 0

    for base_csv in sorted(base.glob("*/severity_*/predictions.csv")):
        rel = base_csv.relative_to(base)
        new_csv = new / rel
        target = out / rel

        if not new_csv.exists():
            print(f"[MISSING] new predictions: {new_csv}")
            missing += 1
            continue
        if target.exists():
            print(f"[SKIP] exists: {target}")
            continue

        b = pd.read_csv(base_csv)
        n = pd.read_csv(new_csv)
        n = n[n["model"] == a.model]
        if n.empty:
            print(f"[MISSING] no '{a.model}' rows in {new_csv}")
            missing += 1
            continue

        merged = pd.concat([b[b["model"] != a.model], n], ignore_index=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(target, index=False)
        done += 1
        print(f"[OK] {rel}: {merged.groupby('model')['image'].nunique().to_dict()}")

    print(f"\nWritten: {done}, missing: {missing}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-root", required=True)
    p.add_argument("--new-root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output-root", required=True)
    main(p.parse_args())