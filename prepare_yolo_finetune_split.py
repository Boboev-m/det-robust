from pathlib import Path
import random
import shutil
import json

# ============================================================
# CONFIG
# ============================================================

SEED = 42
DEV_RATIO = 0.10

DATASET_ROOT = Path("data/bdd100k_yolo")

TRAIN_IMAGE_DIR = DATASET_ROOT / "images" / "train"
TRAIN_LABEL_DIR = DATASET_ROOT / "labels" / "train"

VAL_IMAGE_DIR = DATASET_ROOT / "images" / "val"
VAL_LABEL_DIR = DATASET_ROOT / "labels" / "val"

SPLIT_DIR = Path("data/bdd100k_finetune_split")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
]


# ============================================================
# HELPER
# ============================================================

def count_classes(label_files):

    counts = {
        i: 0
        for i in range(len(CLASS_NAMES))
    }

    images_per_class = {
        i: 0
        for i in range(len(CLASS_NAMES))
    }

    for label_path in label_files:

        if not label_path.exists():
            continue

        classes_in_image = set()

        with open(
            label_path,
            "r",
            encoding="utf-8",
        ) as f:

            for line in f:

                parts = line.strip().split()

                if not parts:
                    continue

                class_id = int(parts[0])

                counts[class_id] += 1
                classes_in_image.add(class_id)

        for class_id in classes_in_image:
            images_per_class[class_id] += 1

    return counts, images_per_class


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n========================================"
    )
    print(
        "PREPARING PAPER-QUALITY TRAIN/DEV SPLIT"
    )
    print(
        "========================================\n"
    )

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Remove old validation copies
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # Current val contains the frozen 2000-image FINAL TEST set.
    # We must remove those copies from the YOLO training dataset.
    #
    # Original BDD100K files are NOT touched.
    # --------------------------------------------------------

    print(
        "Removing old YOLO validation folder..."
    )

    if VAL_IMAGE_DIR.exists():
        shutil.rmtree(
            VAL_IMAGE_DIR
        )

    if VAL_LABEL_DIR.exists():
        shutil.rmtree(
            VAL_LABEL_DIR
        )

    VAL_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VAL_LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 2. Find training images
    # --------------------------------------------------------

    images = sorted(
        [
            p
            for p in TRAIN_IMAGE_DIR.iterdir()
            if p.suffix.lower()
            in IMAGE_EXTENSIONS
        ]
    )

    print(
        f"Training images before split: "
        f"{len(images)}"
    )

    if len(images) == 0:
        raise RuntimeError(
            "No training images found."
        )

    # --------------------------------------------------------
    # 3. Deterministic shuffle
    # --------------------------------------------------------

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        images
    )

    # --------------------------------------------------------
    # 4. 90 / 10 split
    # --------------------------------------------------------

    num_dev = round(
        len(images) * DEV_RATIO
    )

    dev_images = images[
        :num_dev
    ]

    train_images = images[
        num_dev:
    ]

    print(
        f"Train split: {len(train_images)}"
    )

    print(
        f"Dev split:   {len(dev_images)}"
    )

    # --------------------------------------------------------
    # 5. Move dev images + labels
    # --------------------------------------------------------

    print(
        "\nMoving development images..."
    )

    for index, image_path in enumerate(
        dev_images,
        start=1,
    ):

        destination_image = (
            VAL_IMAGE_DIR
            / image_path.name
        )

        shutil.move(
            str(image_path),
            str(destination_image),
        )

        label_path = (
            TRAIN_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        destination_label = (
            VAL_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        if label_path.exists():

            shutil.move(
                str(label_path),
                str(destination_label),
            )

        else:

            print(
                f"[WARNING] Missing label: "
                f"{label_path}"
            )

        if (
            index % 1000 == 0
            or index == len(dev_images)
        ):

            print(
                f"[{index}/{len(dev_images)}]"
            )

    # --------------------------------------------------------
    # 6. Save exact split lists
    # --------------------------------------------------------

    train_names = sorted(
        p.name
        for p in TRAIN_IMAGE_DIR.iterdir()
        if p.suffix.lower()
        in IMAGE_EXTENSIONS
    )

    dev_names = sorted(
        p.name
        for p in VAL_IMAGE_DIR.iterdir()
        if p.suffix.lower()
        in IMAGE_EXTENSIONS
    )

    train_list_path = (
        SPLIT_DIR
        / "train_images.txt"
    )

    dev_list_path = (
        SPLIT_DIR
        / "dev_images.txt"
    )

    with open(
        train_list_path,
        "w",
        encoding="utf-8",
    ) as f:

        for name in train_names:
            f.write(
                name + "\n"
            )

    with open(
        dev_list_path,
        "w",
        encoding="utf-8",
    ) as f:

        for name in dev_names:
            f.write(
                name + "\n"
            )

    # --------------------------------------------------------
    # 7. Class statistics
    # --------------------------------------------------------

    train_label_files = [
        TRAIN_LABEL_DIR
        / f"{Path(name).stem}.txt"
        for name in train_names
    ]

    dev_label_files = [
        VAL_LABEL_DIR
        / f"{Path(name).stem}.txt"
        for name in dev_names
    ]

    train_counts, train_image_counts = (
        count_classes(
            train_label_files
        )
    )

    dev_counts, dev_image_counts = (
        count_classes(
            dev_label_files
        )
    )

    # --------------------------------------------------------
    # 8. Save metadata
    # --------------------------------------------------------

    metadata = {

        "seed": SEED,

        "development_ratio":
            DEV_RATIO,

        "train_images":
            len(train_names),

        "development_images":
            len(dev_names),

        "classes": {},

    }

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):

        metadata[
            "classes"
        ][class_name] = {

            "train_boxes":
                train_counts[class_id],

            "dev_boxes":
                dev_counts[class_id],

            "train_images":
                train_image_counts[
                    class_id
                ],

            "dev_images":
                dev_image_counts[
                    class_id
                ],
        }

    metadata_path = (
        SPLIT_DIR
        / "split_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    print(
        "\n========================================"
    )

    print(
        "TRAIN / DEV SPLIT FINISHED"
    )

    print(
        "========================================"
    )

    print(
        f"\nTrain images: "
        f"{len(train_names)}"
    )

    print(
        f"Dev images:   "
        f"{len(dev_names)}"
    )

    print(
        "\nClass distribution:"
    )

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{class_name:15s} "
            f"train boxes="
            f"{train_counts[class_id]:7d} "
            f"dev boxes="
            f"{dev_counts[class_id]:6d}"
        )

    print(
        "\nSplit files saved to:"
    )

    print(
        SPLIT_DIR
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The frozen BDD100K 2000-image "
        "test subset is NOT part of this "
        "training dataset anymore."
    )


if __name__ == "__main__":
    main()