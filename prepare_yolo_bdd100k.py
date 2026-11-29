from pathlib import Path
import shutil

import pandas as pd


# ============================================================
# PATHS
# ============================================================

CSV_PATH = Path(
    r"data/bdd100k_train_gt.csv"
)

TRAIN_IMAGE_DIR = Path(
    r"datasets/bdd100k/images/100k/train"
)

VAL_IMAGE_DIR = Path(
    r"datasets/bdd100k/images/100k/val"
)

VAL_CSV_PATH = Path(
    r"data/bdd100k_main_2000_gt.csv"
)

OUTPUT_ROOT = Path(
    r"data/bdd100k_yolo"
)


# ============================================================
# YOLO CLASS IDS
# ============================================================

CLASS_TO_ID = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 4,
    "truck": 5,
    "traffic light": 6,
}


# ============================================================
# HELPERS
# ============================================================

def convert_box_to_yolo(
    x1,
    y1,
    x2,
    y2,
    image_width,
    image_height,
):
    box_width = x2 - x1
    box_height = y2 - y1

    x_center = (
        x1 + x2
    ) / 2.0

    y_center = (
        y1 + y2
    ) / 2.0

    x_center /= image_width
    y_center /= image_height
    box_width /= image_width
    box_height /= image_height

    return (
        x_center,
        y_center,
        box_width,
        box_height,
    )


def write_yolo_split(
    df,
    source_image_dir,
    split_name,
):
    image_out_dir = (
        OUTPUT_ROOT
        / "images"
        / split_name
    )

    label_out_dir = (
        OUTPUT_ROOT
        / "labels"
        / split_name
    )

    image_out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    grouped = df.groupby(
        "image"
    )

    total_images = len(grouped)

    print(
        f"\nPreparing {split_name}: "
        f"{total_images} images"
    )

    for idx, (
        image_name,
        image_df,
    ) in enumerate(
        grouped,
        start=1,
    ):
        source_image = (
            source_image_dir
            / image_name
        )

        if not source_image.exists():
            print(
                f"[WARNING] Missing: "
                f"{source_image}"
            )
            continue

        destination_image = (
            image_out_dir
            / image_name
        )

        # Copy image only if not already present
        if not destination_image.exists():
            shutil.copy2(
                source_image,
                destination_image,
            )

        label_path = (
            label_out_dir
            / f"{Path(image_name).stem}.txt"
        )

        lines = []

        for _, row in image_df.iterrows():
            class_name = row[
                "class_name"
            ]

            if class_name not in CLASS_TO_ID:
                continue

            class_id = (
                CLASS_TO_ID[
                    class_name
                ]
            )

            (
                x_center,
                y_center,
                box_width,
                box_height,
            ) = convert_box_to_yolo(
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
                float(row["image_width"]),
                float(row["image_height"]),
            )

            # Safety clipping
            x_center = min(
                max(
                    x_center,
                    0.0,
                ),
                1.0,
            )

            y_center = min(
                max(
                    y_center,
                    0.0,
                ),
                1.0,
            )

            box_width = min(
                max(
                    box_width,
                    0.0,
                ),
                1.0,
            )

            box_height = min(
                max(
                    box_height,
                    0.0,
                ),
                1.0,
            )

            lines.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

        with open(
            label_path,
            "w",
            encoding="utf-8",
        ) as f:
            f.write(
                "\n".join(lines)
            )

        if (
            idx % 1000 == 0
            or idx == total_images
        ):
            print(
                f"[{idx}/{total_images}]"
            )


# ============================================================
# MAIN
# ============================================================

def main():
    train_df = pd.read_csv(
        CSV_PATH
    )

    val_df = pd.read_csv(
        VAL_CSV_PATH
    )

    write_yolo_split(
        df=train_df,
        source_image_dir=
            TRAIN_IMAGE_DIR,
        split_name="train",
    )

    write_yolo_split(
        df=val_df,
        source_image_dir=
            VAL_IMAGE_DIR,
        split_name="val",
    )

    # ========================================================
    # YAML
    # ========================================================

    yaml_path = (
        OUTPUT_ROOT
        / "bdd100k.yaml"
    )

    yaml_text = f"""
path: {OUTPUT_ROOT.resolve().as_posix()}

train: images/train
val: images/val

names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck
  6: traffic light
""".strip()

    with open(
        yaml_path,
        "w",
        encoding="utf-8",
    ) as f:
        f.write(
            yaml_text
        )

    print(
        "\n========================================"
    )

    print(
        "YOLO DATASET PREPARATION FINISHED"
    )

    print(
        "========================================"
    )

    print(
        f"\nDataset root:\n"
        f"{OUTPUT_ROOT}"
    )

    print(
        f"\nYAML:\n"
        f"{yaml_path}"
    )


if __name__ == "__main__":
    main()