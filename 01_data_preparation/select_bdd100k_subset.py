import argparse
import random
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

# Minimum number of IMAGES containing each relatively rare class.
# These are image-level requirements, not number of bounding boxes.
MIN_IMAGES_PER_CLASS = {
    "motorcycle": 150,
    "bicycle": 250,
    "bus": 300,
    "truck": 500,
    "person": 800,
    "traffic light": 800,
}


# ============================================================
# MAIN
# ============================================================

def select_subset(
    gt_csv,
    image_dir,
    output_dir,
    subset_size=2000,
):

    random.seed(RANDOM_SEED)

    gt_csv = Path(gt_csv)
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load GT
    # --------------------------------------------------------

    df = pd.read_csv(gt_csv)

    print(
        f"Total GT rows: {len(df)}"
    )

    print(
        f"Unique images: "
        f"{df['image'].nunique()}"
    )

    # --------------------------------------------------------
    # Verify images physically exist
    # --------------------------------------------------------

    unique_images = sorted(
        df["image"].unique()
    )

    existing_images = [
        img
        for img in unique_images
        if (image_dir / img).exists()
    ]

    missing_images = [
        img
        for img in unique_images
        if not (image_dir / img).exists()
    ]

    print(
        f"Existing images: "
        f"{len(existing_images)}"
    )

    print(
        f"Missing images: "
        f"{len(missing_images)}"
    )

    valid_df = df[
        df["image"].isin(existing_images)
    ].copy()

    # --------------------------------------------------------
    # Build image -> classes mapping
    # --------------------------------------------------------

    image_classes = (
        valid_df.groupby("image")["class_name"]
        .apply(set)
        .to_dict()
    )

    # --------------------------------------------------------
    # Select rare-class images
    # --------------------------------------------------------

    selected = set()

    for class_name, target_count in (
        MIN_IMAGES_PER_CLASS.items()
    ):

        candidates = [
            img
            for img, classes in image_classes.items()
            if class_name in classes
        ]

        random.shuffle(candidates)

        # Images already selected for another class can
        # simultaneously satisfy this class requirement.
        currently_selected = [
            img
            for img in selected
            if class_name in image_classes[img]
        ]

        needed = (
            target_count
            - len(currently_selected)
        )

        if needed <= 0:
            continue

        available = [
            img
            for img in candidates
            if img not in selected
        ]

        take = min(
            needed,
            len(available),
        )

        selected.update(
            available[:take]
        )

        print(
            f"{class_name:15s}: "
            f"requested={target_count}, "
            f"available={len(candidates)}, "
            f"selected now="
            f"{sum(class_name in image_classes[i] for i in selected)}"
        )

    # --------------------------------------------------------
    # Fill remaining positions randomly
    # --------------------------------------------------------

    remaining_slots = (
        subset_size - len(selected)
    )

    if remaining_slots < 0:
        raise RuntimeError(
            "Rare-class requirements selected "
            "more images than subset_size."
        )

    remaining_images = [
        img
        for img in existing_images
        if img not in selected
    ]

    random.shuffle(
        remaining_images
    )

    selected.update(
        remaining_images[:remaining_slots]
    )

    selected = sorted(selected)

    # --------------------------------------------------------
    # Final safety check
    # --------------------------------------------------------

    if len(selected) != subset_size:
        raise RuntimeError(
            f"Expected {subset_size} images, "
            f"but selected {len(selected)}."
        )

    # --------------------------------------------------------
    # Subset ground truth
    # --------------------------------------------------------

    subset_df = valid_df[
        valid_df["image"].isin(selected)
    ].copy()

    # --------------------------------------------------------
    # Save image list
    # --------------------------------------------------------

    image_list_path = (
        output_dir
        / f"bdd100k_main_{subset_size}_images.txt"
    )

    with open(
        image_list_path,
        "w",
        encoding="utf-8",
    ) as f:

        for image_name in selected:
            f.write(
                image_name + "\n"
            )

    # --------------------------------------------------------
    # Save GT
    # --------------------------------------------------------

    subset_gt_path = (
        output_dir
        / f"bdd100k_main_{subset_size}_gt.csv"
    )

    subset_df.to_csv(
        subset_gt_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save image-level class matrix
    # --------------------------------------------------------

    classes = sorted(
        subset_df["class_name"].unique()
    )

    matrix_rows = []

    for image_name in selected:

        image_rows = subset_df[
            subset_df["image"] == image_name
        ]

        row = {
            "image": image_name
        }

        for cls in classes:

            row[cls] = int(
                (
                    image_rows["class_name"]
                    == cls
                ).sum()
            )

        matrix_rows.append(row)

    matrix_df = pd.DataFrame(
        matrix_rows
    )

    matrix_path = (
        output_dir
        / f"bdd100k_main_{subset_size}_image_stats.csv"
    )

    matrix_df.to_csv(
        matrix_path,
        index=False,
    )

    # ========================================================
    # REPORT
    # ========================================================

    print(
        "\n========================================"
    )
    print(
        "BDD100K EXPERIMENTAL SUBSET CREATED"
    )
    print(
        "========================================"
    )

    print(
        f"\nRandom seed: {RANDOM_SEED}"
    )

    print(
        f"Selected images: "
        f"{len(selected)}"
    )

    print(
        f"Total GT objects: "
        f"{len(subset_df)}"
    )

    print(
        "\nBounding boxes per class:"
    )

    print(
        subset_df[
            "class_name"
        ].value_counts().sort_index()
    )

    print(
        "\nImages containing each class:"
    )

    for cls in sorted(
        subset_df[
            "class_name"
        ].unique()
    ):

        count = subset_df[
            subset_df["class_name"] == cls
        ]["image"].nunique()

        print(
            f"{cls:15s}: {count}"
        )

    print(
        "\nObject scale statistics:"
    )

    print(
        subset_df[
            "box_area"
        ].describe()
    )

    print(
        "\nFiles saved:"
    )

    print(image_list_path)
    print(subset_gt_path)
    print(matrix_path)


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gt",
        required=True,
        help="Full BDD100K ground-truth CSV",
    )

    parser.add_argument(
        "--images",
        required=True,
        help="BDD100K validation image folder",
    )

    parser.add_argument(
        "--output-dir",
        default="data",
    )

    parser.add_argument(
        "--size",
        type=int,
        default=2000,
    )

    args = parser.parse_args()

    select_subset(
        gt_csv=args.gt,
        image_dir=args.images,
        output_dir=args.output_dir,
        subset_size=args.size,
    )