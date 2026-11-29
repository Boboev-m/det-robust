import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image


# ============================================================
# CLASS MAPPING
# ============================================================

# BDD100K names -> common COCO-style names
CLASS_MAP = {
    "person": "person",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motor": "motorcycle",
    "bike": "bicycle",
    "traffic light": "traffic light",
}

TARGET_CLASSES = set(CLASS_MAP.keys())


# ============================================================
# LOAD JSON
# ============================================================

def load_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# PARSE ONE ANNOTATION FILE
# ============================================================

def parse_annotation(json_path, image_dir):

    data = load_json(json_path)

    # --------------------------------------------------------
    # IMAGE NAME
    # --------------------------------------------------------

    image_name = data.get("name")

    if image_name:
        image_name = Path(image_name).name

        if not Path(image_name).suffix:
            image_name += ".jpg"
    else:
        image_name = json_path.stem + ".jpg"

    image_path = image_dir / image_name

    if not image_path.exists():
        print(f"[WARNING] Missing image: {image_path}")
        return []

    # --------------------------------------------------------
    # IMAGE SIZE
    # --------------------------------------------------------

    with Image.open(image_path) as img:
        image_width, image_height = img.size

    # --------------------------------------------------------
    # GET FRAME
    # --------------------------------------------------------

    frames = data.get("frames", [])

    if not frames:
        return []

    frame = frames[0]

    # --------------------------------------------------------
    # IMAGE-LEVEL ATTRIBUTES
    # --------------------------------------------------------

    frame_attributes = frame.get("attributes", {})

    weather = frame_attributes.get("weather", "")
    scene = frame_attributes.get("scene", "")
    timeofday = frame_attributes.get("timeofday", "")

    # --------------------------------------------------------
    # OBJECTS
    # --------------------------------------------------------

    objects = frame.get("objects", [])

    rows = []

    for obj in objects:

        bdd_category = obj.get("category", "")

        if bdd_category not in TARGET_CLASSES:
            continue

        box = obj.get("box2d")

        if not box:
            continue

        try:

            x1 = float(box["x1"])
            y1 = float(box["y1"])
            x2 = float(box["x2"])
            y2 = float(box["y2"])

        except (KeyError, TypeError, ValueError):
            continue

        # ----------------------------------------------------
        # VALID BOX
        # ----------------------------------------------------

        if x2 <= x1 or y2 <= y1:
            continue

        # ----------------------------------------------------
        # CLIP TO IMAGE
        # ----------------------------------------------------

        x1 = max(0.0, min(x1, image_width))
        y1 = max(0.0, min(y1, image_height))
        x2 = max(0.0, min(x2, image_width))
        y2 = max(0.0, min(y2, image_height))

        if x2 <= x1 or y2 <= y1:
            continue

        box_width = x2 - x1
        box_height = y2 - y1
        box_area = box_width * box_height

        # ----------------------------------------------------
        # OBJECT ATTRIBUTES
        # ----------------------------------------------------

        obj_attributes = obj.get("attributes", {})

        occluded = obj_attributes.get("occluded", False)
        truncated = obj_attributes.get("truncated", False)

        rows.append(
            {
                "image": image_name,

                "class_name": CLASS_MAP[bdd_category],
                "bdd_category": bdd_category,

                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,

                "box_width": box_width,
                "box_height": box_height,
                "box_area": box_area,

                "image_width": image_width,
                "image_height": image_height,

                "weather": weather,
                "scene": scene,
                "timeofday": timeofday,

                "occluded": bool(occluded),
                "truncated": bool(truncated),
            }
        )

    return rows


# ============================================================
# CONVERT COMPLETE DATASET
# ============================================================

def convert_bdd100k(label_dir, image_dir, output_csv):

    label_dir = Path(label_dir)
    image_dir = Path(image_dir)
    output_csv = Path(output_csv)

    json_files = sorted(label_dir.glob("*.json"))

    print(f"Found {len(json_files)} annotation files.")

    all_rows = []

    missing_images = 0
    files_with_objects = 0

    for i, json_path in enumerate(json_files, start=1):

        if i % 500 == 0 or i == 1:
            print(
                f"[{i}/{len(json_files)}] "
                f"{json_path.name}"
            )

        rows = parse_annotation(
            json_path=json_path,
            image_dir=image_dir,
        )

        if rows:
            files_with_objects += 1

        all_rows.extend(rows)

    # --------------------------------------------------------
    # DATAFRAME
    # --------------------------------------------------------

    columns = [
        "image",
        "class_name",
        "bdd_category",

        "x1",
        "y1",
        "x2",
        "y2",

        "box_width",
        "box_height",
        "box_area",

        "image_width",
        "image_height",

        "weather",
        "scene",
        "timeofday",

        "occluded",
        "truncated",
    ]

    df = pd.DataFrame(
        all_rows,
        columns=columns,
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_csv,
        index=False,
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n==========================================")
    print("BDD100K ground-truth conversion finished")
    print("==========================================")

    print("\nOutput:")
    print(output_csv)

    print(
        f"\nTotal bounding boxes: "
        f"{len(df)}"
    )

    print(
        f"Images containing target classes: "
        f"{files_with_objects}"
    )

    if not df.empty:

        print("\nObjects per class:")

        print(
            df["class_name"]
            .value_counts()
            .sort_index()
        )

        print(
            "\nUnique images containing "
            "target objects:"
        )

        print(
            df["image"].nunique()
        )

        print("\nWeather distribution:")

        print(
            df.drop_duplicates("image")[
                "weather"
            ].value_counts(
                dropna=False
            )
        )

        print("\nScene distribution:")

        print(
            df.drop_duplicates("image")[
                "scene"
            ].value_counts(
                dropna=False
            )
        )

        print("\nTime-of-day distribution:")

        print(
            df.drop_duplicates("image")[
                "timeofday"
            ].value_counts(
                dropna=False
            )
        )

        print("\nOccluded objects:")

        print(
            df["occluded"]
            .value_counts(
                dropna=False
            )
        )

        print("\nTruncated objects:")

        print(
            df["truncated"]
            .value_counts(
                dropna=False
            )
        )


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--labels",
        required=True,
        help="BDD100K validation JSON folder",
    )

    parser.add_argument(
        "--images",
        required=True,
        help="BDD100K validation image folder",
    )

    parser.add_argument(
        "--output",
        default="data/bdd100k_val_gt.csv",
        help="Output CSV path",
    )

    args = parser.parse_args()

    convert_bdd100k(
        label_dir=args.labels,
        image_dir=args.images,
        output_csv=args.output,
    )