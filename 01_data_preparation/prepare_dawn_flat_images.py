from pathlib import Path
import os
import shutil

import pandas as pd


# ============================================================
# PATHS
# ============================================================

MANIFEST_CSV = Path(
    r"data/dawn_eval/dawn_images.csv"
)

OUTPUT_ROOT = Path(
    r"data/dawn_eval/images"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD MANIFEST
# ============================================================

df = pd.read_csv(
    MANIFEST_CSV
)


# ============================================================
# CREATE FLAT WEATHER DIRECTORIES
# ============================================================

for weather in [
    "fog",
    "rain",
    "sand",
    "snow",
]:

    weather_df = df[
        df["weather"] == weather
    ].copy()

    output_dir = (
        OUTPUT_ROOT
        / weather
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    linked = 0
    copied = 0
    existing = 0

    for _, row in weather_df.iterrows():

        source = Path(
            row["path"]
        )

        destination = (
            output_dir
            / row["image"]
        )

        if not source.exists():
            raise FileNotFoundError(
                f"Missing source image:\n{source}"
            )

        if destination.exists():
            existing += 1
            continue

        # Try a hard link first.
        # This uses almost no additional disk space.
        try:

            os.link(
                source,
                destination,
            )

            linked += 1

        except OSError:

            # Fallback if hard linking is unavailable.
            shutil.copy2(
                source,
                destination,
            )

            copied += 1

    print()
    print("=" * 70)
    print(weather.upper())
    print("=" * 70)

    print(
        "Expected:",
        len(weather_df)
    )

    print(
        "Hard-linked:",
        linked
    )

    print(
        "Copied:",
        copied
    )

    print(
        "Already existed:",
        existing
    )

    actual = len(
        list(
            output_dir.glob("*.jpg")
        )
    )

    print(
        "Images in output folder:",
        actual
    )

    if actual != len(weather_df):
        raise RuntimeError(
            f"{weather}: expected {len(weather_df)} "
            f"images but found {actual}"
        )


print()
print("=" * 70)
print("DAWN FLAT IMAGE DIRECTORIES READY")
print("=" * 70)

print(
    OUTPUT_ROOT
)