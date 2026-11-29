import json
from pathlib import Path

IMAGE_LIST = Path("data/bdd100k_main_2000_images.txt")

BDD_JSON = Path(
    r"datasets/bdd100k_labels_images_val.json/bdd100k_labels_images_val.json"
    )

OUTPUT_FILE = Path(
    "data/bdd100k_main_daytime_1250_images.txt"
)


def main():
    # Load frozen 2000-image subset
    with open(IMAGE_LIST, "r", encoding="utf-8") as f:
        selected_images = {
            line.strip()
            for line in f
            if line.strip()
        }

    # Load BDD100K validation annotations
    with open(BDD_JSON, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    daytime_images = []

    for item in annotations:
        name = item.get("name")

        if name not in selected_images:
            continue

        attributes = item.get("attributes", {})
        timeofday = attributes.get("timeofday", "")

        if timeofday == "daytime":
            daytime_images.append(name)

    # Sort for reproducibility
    daytime_images = sorted(daytime_images)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for name in daytime_images:
            f.write(name + "\n")

    print("=" * 60)
    print("Daytime subset created")
    print("=" * 60)
    print(f"Original frozen subset : {len(selected_images)}")
    print(f"Daytime images         : {len(daytime_images)}")
    print(f"Output file            : {OUTPUT_FILE}")

    if len(daytime_images) != 1250:
        print()
        print(
            "WARNING: Expected 1250 daytime images, "
            f"but found {len(daytime_images)}."
        )


if __name__ == "__main__":
    main()