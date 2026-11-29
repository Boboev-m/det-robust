from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# CONFIG
# ============================================================

IMAGE_NAME = "b1c9c847-3bda4659.jpg"

ORIGINAL_DIR = Path(
    r"datasets/bdd100k/images/100k/val"
)

CORRUPTION_DIR = Path(
    r"data/corruptions_pilot"
)

OUTPUT_PATH = Path(
    r"results/corruption_contact_sheet.jpg"
)

CORRUPTIONS = [
    "fog",
    "rain",
    "motion_blur",
    "defocus_blur",
    "gaussian_noise",
    "low_light",
]

SEVERITIES = [1, 2, 3, 4, 5]

# ============================================================
# SETTINGS
# ============================================================

CELL_WIDTH = 320
CELL_HEIGHT = 200

LABEL_HEIGHT = 35


def resize_keep_ratio(image, width, height):

    image = image.copy()
    image.thumbnail((width, height))

    canvas = Image.new(
        "RGB",
        (width, height),
        "white",
    )

    x = (width - image.width) // 2
    y = (height - image.height) // 2

    canvas.paste(
        image,
        (x, y),
    )

    return canvas


# ============================================================
# CREATE SHEET
# ============================================================

rows = len(CORRUPTIONS)

# original + severity 1-5
columns = 6

sheet_width = columns * CELL_WIDTH
sheet_height = rows * (CELL_HEIGHT + LABEL_HEIGHT)

sheet = Image.new(
    "RGB",
    (sheet_width, sheet_height),
    "white",
)

draw = ImageDraw.Draw(sheet)

original_path = ORIGINAL_DIR / IMAGE_NAME

original = Image.open(
    original_path
).convert("RGB")

for row_index, corruption in enumerate(CORRUPTIONS):

    y_start = row_index * (
        CELL_HEIGHT + LABEL_HEIGHT
    )

    # --------------------------------------------------------
    # ORIGINAL
    # --------------------------------------------------------

    original_resized = resize_keep_ratio(
        original,
        CELL_WIDTH,
        CELL_HEIGHT,
    )

    sheet.paste(
        original_resized,
        (0, y_start + LABEL_HEIGHT),
    )

    draw.text(
        (10, y_start + 8),
        f"{corruption} - original",
        fill="black",
    )

    # --------------------------------------------------------
    # SEVERITIES
    # --------------------------------------------------------

    for severity in SEVERITIES:

        corrupted_path = (
            CORRUPTION_DIR
            / corruption
            / f"severity_{severity}"
            / IMAGE_NAME
        )

        if not corrupted_path.exists():

            print(
                f"Missing: {corrupted_path}"
            )

            continue

        corrupted = Image.open(
            corrupted_path
        ).convert("RGB")

        corrupted = resize_keep_ratio(
            corrupted,
            CELL_WIDTH,
            CELL_HEIGHT,
        )

        x_start = severity * CELL_WIDTH

        sheet.paste(
            corrupted,
            (
                x_start,
                y_start + LABEL_HEIGHT,
            ),
        )

        draw.text(
            (
                x_start + 10,
                y_start + 8,
            ),
            f"S{severity}",
            fill="black",
        )

# ============================================================
# SAVE
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

sheet.save(
    OUTPUT_PATH,
    quality=95,
)

print(
    f"Saved contact sheet to:\n"
    f"{OUTPUT_PATH}"
)