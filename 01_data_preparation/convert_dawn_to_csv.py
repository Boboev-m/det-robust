from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd


# ============================================================
# PATHS
# ============================================================

DAWN_ROOT = Path(
    r"datasets/dawn"
)

OUTPUT_CSV = Path(
    r"data/dawn_gt.csv"
)

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# WEATHER FOLDERS
# ============================================================

WEATHER_FOLDERS = {
    "fog": "Fog",
    "rain": "Rain",
    "sand": "Sand",
    "snow": "Snow",
}


# ============================================================
# TARGET CLASSES
# ============================================================

TARGET_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
}


# ============================================================
# CLASS NORMALIZATION
# ============================================================

CLASS_ALIASES = {
    "motorbike": "motorcycle",
    "bike": "bicycle",
    "pedestrian": "person",
}


def normalize_class_name(name):

    name = (
        name
        .strip()
        .lower()
    )

    if name in CLASS_ALIASES:
        name = CLASS_ALIASES[name]

    return name


# ============================================================
# PARSE XML
# ============================================================

rows = []

all_classes = set()

image_count = 0
xml_count = 0
kept_boxes = 0
ignored_boxes = 0


for weather_name, folder_name in WEATHER_FOLDERS.items():

    voc_dir = (
        DAWN_ROOT
        / folder_name
        / f"{folder_name}_PASCAL_VOC"
    )

    if not voc_dir.exists():
        raise FileNotFoundError(
            f"Missing folder:\n{voc_dir}"
        )

    xml_files = sorted(
        voc_dir.glob("*.xml")
    )

    print()
    print("=" * 80)
    print(weather_name.upper())
    print("=" * 80)

    print(
        "XML files:",
        len(xml_files)
    )

    xml_count += len(xml_files)

    for xml_path in xml_files:

        tree = ET.parse(
            xml_path
        )

        root = tree.getroot()

        filename_node = root.find(
            "filename"
        )

        if filename_node is None:
            image_name = (
                xml_path.stem
                + ".jpg"
            )
        else:
            image_name = (
                filename_node.text
                .strip()
            )

        size_node = root.find(
            "size"
        )

        if size_node is None:
            raise ValueError(
                f"No image size in:\n{xml_path}"
            )

        width = int(
            size_node
            .find("width")
            .text
        )

        height = int(
            size_node
            .find("height")
            .text
        )

        image_count += 1

        for obj in root.findall(
            "object"
        ):

            name_node = obj.find(
                "name"
            )

            if name_node is None:
                continue

            raw_class = (
                name_node.text
                .strip()
            )

            class_name = normalize_class_name(
                raw_class
            )

            all_classes.add(
                class_name
            )

            bbox = obj.find(
                "bndbox"
            )

            if bbox is None:
                continue

            x1 = float(
                bbox.find(
                    "xmin"
                ).text
            )

            y1 = float(
                bbox.find(
                    "ymin"
                ).text
            )

            x2 = float(
                bbox.find(
                    "xmax"
                ).text
            )

            y2 = float(
                bbox.find(
                    "ymax"
                ).text
            )

            if class_name not in TARGET_CLASSES:

                ignored_boxes += 1
                continue

            rows.append(
                {
                    "image":
                        image_name,

                    "weather":
                        weather_name,

                    "class_name":
                        class_name,

                    "x1":
                        x1,

                    "y1":
                        y1,

                    "x2":
                        x2,

                    "y2":
                        y2,

                    "width":
                        width,

                    "height":
                        height,
                }
            )

            kept_boxes += 1


# ============================================================
# SAVE
# ============================================================

df = pd.DataFrame(
    rows
)

df.to_csv(
    OUTPUT_CSV,
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 80)
print("DAWN CONVERSION COMPLETE")
print("=" * 80)

print(
    "\nXML files processed:",
    xml_count
)

print(
    "Images processed:",
    image_count
)

print(
    "Kept boxes:",
    kept_boxes
)

print(
    "Ignored boxes:",
    ignored_boxes
)

print(
    "\nAll detected classes:"
)

for class_name in sorted(
    all_classes
):
    print(
        " -",
        class_name
    )


print()
print("=" * 80)
print("TARGET CLASS COUNTS")
print("=" * 80)

if len(df) > 0:

    print(
        df["class_name"]
        .value_counts()
        .sort_index()
    )

    print()
    print("=" * 80)
    print("WEATHER COUNTS")
    print("=" * 80)

    print(
        df.groupby(
            "weather"
        )["image"]
        .nunique()
    )

    print()
    print("=" * 80)
    print("BOX COUNTS BY WEATHER")
    print("=" * 80)

    print(
        df.groupby(
            "weather"
        )
        .size()
    )


print()
print(
    "Saved to:",
    OUTPUT_CSV
)