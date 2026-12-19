from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

DAWN_ROOT = Path(
    r"datasets/dawn"
)

GT_CSV = Path(
    r"data/dawn_gt.csv"
)

OUTPUT_DIR = Path(
    r"data/dawn_eval"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# WEATHER MAPPING
# ============================================================

WEATHER_MAP = {
    "Fog": "fog",
    "Rain": "rain",
    "Sand": "sand",
    "Snow": "snow",
}


# ============================================================
# LOAD FILTERED GT
# ============================================================

gt_df = pd.read_csv(
    GT_CSV
)


# ============================================================
# FIND ALL DAWN IMAGES
# ============================================================

rows = []

for folder_name, weather_name in WEATHER_MAP.items():

    weather_root = (
        DAWN_ROOT
        / folder_name
    )

    if not weather_root.exists():
        raise FileNotFoundError(
            f"Missing weather folder:\n{weather_root}"
        )

    # Search recursively because the JPG files are
    # not necessarily inside the Pascal VOC folder.
    image_files = sorted(
        weather_root.rglob("*.jpg")
    )

    print(
        f"{weather_name:10s}: "
        f"{len(image_files)} images"
    )

    for image_path in image_files:

        rows.append(
            {
                "image":
                    image_path.name,

                "weather":
                    weather_name,

                "path":
                    str(
                        image_path.resolve()
                    ),
            }
        )


# ============================================================
# CREATE MANIFEST
# ============================================================

manifest_df = pd.DataFrame(
    rows,
    columns=[
        "image",
        "weather",
        "path",
    ]
)


# ============================================================
# BASIC CHECKS
# ============================================================

print()
print("=" * 80)
print("DAWN IMAGE MANIFEST")
print("=" * 80)

print(
    "Total images:",
    len(manifest_df)
)

if manifest_df.empty:
    raise RuntimeError(
        "No DAWN JPG images were found. "
        "Check the DAWN_ROOT path."
    )

print()

print(
    manifest_df[
        "weather"
    ]
    .value_counts()
    .sort_index()
)


# ============================================================
# CHECK DUPLICATE FILENAMES
# ============================================================

duplicate_names = (
    manifest_df[
        manifest_df[
            "image"
        ].duplicated(
            keep=False
        )
    ]
    .sort_values(
        "image"
    )
)


print()
print("=" * 80)
print("DUPLICATE IMAGE NAMES")
print("=" * 80)

if duplicate_names.empty:

    print(
        "No duplicate image filenames found."
    )

else:

    print(
        duplicate_names.to_string(
            index=False
        )
    )


# ============================================================
# CHECK WHICH IMAGES HAVE TARGET GT
# ============================================================

gt_images = set(
    gt_df[
        "image"
    ].astype(str)
)

manifest_df[
    "has_target_gt"
] = (
    manifest_df[
        "image"
    ]
    .astype(str)
    .isin(
        gt_images
    )
)


print()
print("=" * 80)
print("TARGET-GT COVERAGE")
print("=" * 80)

coverage = (
    manifest_df
    .groupby(
        "weather"
    )[
        "has_target_gt"
    ]
    .agg(
        [
            "count",
            "sum",
        ]
    )
)

coverage.columns = [
    "total_images",
    "images_with_target_gt",
]

coverage[
    "images_without_target_gt"
] = (
    coverage[
        "total_images"
    ]
    -
    coverage[
        "images_with_target_gt"
    ]
)

print(
    coverage
)


# ============================================================
# SAVE MASTER MANIFEST
# ============================================================

manifest_path = (
    OUTPUT_DIR
    / "dawn_images.csv"
)

manifest_df.to_csv(
    manifest_path,
    index=False,
)


# ============================================================
# CREATE MASTER IMAGE LIST WITH FULL PATHS
# ============================================================

all_paths_txt = (
    OUTPUT_DIR
    / "dawn_all_image_paths.txt"
)

manifest_df[
    "path"
].to_csv(
    all_paths_txt,
    index=False,
    header=False,
)


# ============================================================
# CREATE PER-WEATHER FILES
# ============================================================

for weather in [
    "fog",
    "rain",
    "sand",
    "snow",
]:

    weather_manifest = (
        manifest_df[
            manifest_df[
                "weather"
            ]
            == weather
        ]
        .copy()
    )

    weather_gt = (
        gt_df[
            gt_df[
                "weather"
            ]
            == weather
        ]
        .copy()
    )


    # --------------------------------------------------------
    # IMAGE NAMES
    # --------------------------------------------------------

    image_names_path = (
        OUTPUT_DIR
        / f"{weather}_images.txt"
    )

    weather_manifest[
        "image"
    ].to_csv(
        image_names_path,
        index=False,
        header=False,
    )


    # --------------------------------------------------------
    # FULL IMAGE PATHS
    # --------------------------------------------------------

    image_paths_path = (
        OUTPUT_DIR
        / f"{weather}_image_paths.txt"
    )

    weather_manifest[
        "path"
    ].to_csv(
        image_paths_path,
        index=False,
        header=False,
    )


    # --------------------------------------------------------
    # GT CSV
    # --------------------------------------------------------

    gt_path = (
        OUTPUT_DIR
        / f"{weather}_gt.csv"
    )

    weather_gt.to_csv(
        gt_path,
        index=False,
    )


    print()
    print(
        f"{weather.upper()}:"
    )

    print(
        " images:",
        len(
            weather_manifest
        )
    )

    print(
        " target boxes:",
        len(
            weather_gt
        )
    )

    print(
        " image names:",
        image_names_path
    )

    print(
        " image paths:",
        image_paths_path
    )

    print(
        " GT:",
        gt_path
    )


# ============================================================
# SAVE ALL TARGET GT
# ============================================================

all_gt_path = (
    OUTPUT_DIR
    / "dawn_all_gt.csv"
)

gt_df.to_csv(
    all_gt_path,
    index=False,
)


# ============================================================
# CHECK EXPECTED IMAGE COUNT
# ============================================================

expected_count = 1027

if len(manifest_df) != expected_count:

    print()
    print(
        "WARNING:"
    )

    print(
        f"Expected {expected_count} images "
        f"but found {len(manifest_df)}."
    )

else:

    print()
    print(
        f"Image count check passed: "
        f"{expected_count}"
    )


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 80)
print("DAWN EVALUATION FILES READY")
print("=" * 80)

print(
    "Manifest:",
    manifest_path
)

print(
    "All image paths:",
    all_paths_txt
)

print(
    "All target GT:",
    all_gt_path
)