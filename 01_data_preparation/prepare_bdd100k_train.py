import argparse
import json
from pathlib import Path
from PIL import Image 
import pandas as pd 


# ============================================================
# COMMON CLASS MAPPING
# ============================================================

CLASS_MAP = {
    "person": "person",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motor": "motorcycle",
    "bike": "bicycle",
    "traffic light": "traffic light",
}


# ============================================================
# MAIN
# ============================================================

def main(
    image_dir,
    label_dir,
    output_csv,    
    keep_riders=False,
):

    # Optional: also keep BDD100K 'rider' boxes (class name 'rider').
    # Default is the original behaviour (riders dropped).
    class_map = dict(CLASS_MAP)
    if keep_riders:
        class_map["rider"] = "rider"

    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_csv = Path(output_csv)

    rows = []

    json_files = sorted(
        label_dir.glob("*.json")
    )

    print(
        f"Found {len(json_files)} JSON label files"
    )

    processed_images = 0
    skipped_images = 0

    for idx, json_path in enumerate(
        json_files,
        start=1,
    ):

        with open(
            json_path,
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        image_stem = data.get(
            "name",
            json_path.stem,
        )

        iamge_name = (
            image_stem
            if image_stem.lower().endswith(
                ".jpg"
            )
            else image_stem + ".jpg"
        )

        image_path = (
            image_dir
            / iamge_name
        )

        if not image_path.exists():

            skipped_images += 1

            print(
                f"[WARNING] Missing image: "
                f"{image_path}"
            )

            continue

        frames = data.get(
            "frames",
            []
        )

        if not frames:
            continue

        objects = frames[0].get(
            "objects",
            []
        )

        image_width = None
        image_height = None

        # Read image size only once
        with Image.open(
            image_path
        ) as img:

            image_width, image_height = (
                img.size
            )
        
        added_any = False

        for obj in objects:

            category = obj.get(
                "category"
            )

            if category not in class_map:
                continue

            box = obj.get(
                "box2d"
            )

            if not box:
                continue

            x1 = float(
                box["x1"]
            )

            y1 = float(
                box["y1"]
            )

            x2 = float(
                box["x2"]
            )

            y2 = float(
                box["y2"]
            )

            # Clip to image
            x1 = max(
                0.0,
                min(
                    x1,
                    image_width,
                ),
            )

            y1 = max(
                0.0,
                min(
                    y1,
                    image_height,
                ),
            )

            x2 = max(
                0.0,
                min(
                    x2,
                    image_width,
                ),
            )

            y2 = max(
                0.0,
                min(
                    y2,
                    image_height,
                ),
            )

            width = x2 - x1
            height = y2 - y1

            if (
                width <= 0
                or height <= 0
            ):
                continue

            rows.append(
                {
                    "image":
                        iamge_name,

                    "class_name":
                    class_map[
                        category
                    ],

                    "x1":
                        x1,

                    "y1":
                        y1,

                    "x2":
                        x2,

                    "y2":
                        y2,

                    "image_width":
                        image_width,

                    "image_height":
                        image_height,

                    "box_width":
                        width,

                    "box_height":
                        height,

                    "box_area":
                        width * height,
                }
            )

            added_any = True

        if added_any:
            processed_images += 1

        if (
            idx % 1000 == 0
            or idx == len(json_files)
        ):

            print(
                f"[{idx}/{len(json_files)}]"
                f"processed"
            )


    # ========================================================
    # SAVE
    # ========================================================

    df = pd.DataFrame(
        rows
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_csv,
        index=False,
    )


    print(
        "\n========================================"
    )

    print(
        "BDD100K TRAIN PREPARATION FINISHED"
    )

    print(
        "========================================"
    )

    print(
        f"\nOutput:\n{output_csv}"
    )

    print(
        f"\nImages with target classes: "
        f"{df['image'].nunique()}"
    )

    print(
        f"Total boxes: "
        f"{len(df)}"
    )

    print(
        "\nBoxes per class:"
    )

    print(
        df[
            "class_name"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nImages per class:"
    )

    print(
        df.groupby(
            "class_name"
        )["image"]
        .nunique()
        .sort_index()
    )

    print(
        f"\nSkipped missing images: "
        f"{skipped_images}"
    )


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-dir",
        required=True,
    )

    parser.add_argument(
        "--label-dir",
        required=True,
    )

    parser.add_argument(
        "--output",
        default=
        "data/bdd100k_train_gt.csv",
    )

    parser.add_argument(
        "--keep-riders",
        action="store_true",
        help="also keep 'rider' boxes (default: dropped)",
    )

    args = parser.parse_args()

    main(
        image_dir=
            args.image_dir,

        label_dir=
            args.label_dir,

        output_csv=
            args.output,

        keep_riders=
            args.keep_riders,
    )