"""
generate_corruptions.py

Generates six corruption types at five severity levels each.

  * fog, motion_blur, defocus_blur, gaussian_noise : imagecorruptions library (levels 1-5)
  * rain      : two-layer soft streaks (distant and near), alpha-blended, with haze
  * low_light : brightness reduction plus sensor-like Gaussian noise

All custom parameters are written to corruption_params.json in the output folder.
Generation is deterministic: the seed is derived from image name, corruption and severity.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from imagecorruptions import corrupt


# ============================================================
# CONFIGURATION
# ============================================================

NUM_SEVERITIES = 5

CORRUPTIONS = [
    "fog",
    "rain",
    "motion_blur",
    "defocus_blur",
    "gaussian_noise",
    "low_light",
]

STANDARD_CORRUPTIONS = ("fog", "motion_blur", "defocus_blur", "gaussian_noise")

# ---------------- LOW LIGHT ----------------
LOW_LIGHT_PARAMS = {
    1: {"brightness": 0.55, "noise_sigma": 0.010},
    2: {"brightness": 0.40, "noise_sigma": 0.016},
    3: {"brightness": 0.28, "noise_sigma": 0.024},
    4: {"brightness": 0.18, "noise_sigma": 0.032},
    5: {"brightness": 0.10, "noise_sigma": 0.040},
}

# ---------------- RAIN ----------------
# Two layers of soft, semi-transparent streaks (distant = short/faint, near = longer/brighter),
# blended with alpha on top of a slightly darkened, hazy image.
# near / far : streaks per megapixel in the near and distant layers
# length     : near-streak length in pixels for a 720-px-high image (scaled with height)
# alpha      : opacity of the rain layer
# darken     : global brightness multiplier
# haze       : blend weight toward the local ambient colour (reduces contrast)
RAIN_PARAMS = {
    1: {"near": 400,  "far": 1300, "length": 28, "alpha": 0.40, "darken": 0.88, "haze": 0.12},
    2: {"near": 700,  "far": 2300, "length": 36, "alpha": 0.47, "darken": 0.82, "haze": 0.18},
    3: {"near": 1100, "far": 3600, "length": 46, "alpha": 0.55, "darken": 0.76, "haze": 0.25},
    4: {"near": 1600, "far": 5200, "length": 56, "alpha": 0.62, "darken": 0.68, "haze": 0.32},
    5: {"near": 2200, "far": 7200, "length": 68, "alpha": 0.68, "darken": 0.60, "haze": 0.38},
}
RAIN_SLANT_DEG = 8.0
RAIN_SLANT_JITTER_DEG = 2.0
RAIN_FAR_LENGTH_FACTOR = 0.45
RAIN_BLUR_SIGMA = 1.0
RAIN_AIRLIGHT_GRAY = 0.65


# ============================================================
# DETERMINISTIC SEED
# ============================================================

def stable_seed(image_name, corruption, severity):
    text = f"{image_name}_{corruption}_{severity}"
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# ============================================================
# STANDARD CORRUPTIONS
# ============================================================

def apply_standard_corruption(image, corruption_name, severity):
    return corrupt(image, corruption_name=corruption_name, severity=severity)


# ============================================================
# LOW LIGHT
# ============================================================

def apply_low_light(image, severity, rng):
    p = LOW_LIGHT_PARAMS[severity]
    img = image.astype(np.float32) / 255.0
    dark = img * p["brightness"]
    noise = rng.normal(0.0, p["noise_sigma"], dark.shape).astype(np.float32)
    dark = np.clip(dark + noise, 0.0, 1.0)
    return (dark * 255).astype(np.uint8)


# ============================================================
# RAIN
# ============================================================

def _draw_streaks(layer, rng, count, length, lo, hi):
    h, w = layer.shape
    xs = rng.randint(0, w, count)
    ys = rng.randint(0, h, count)
    lengths = length * rng.uniform(0.6, 1.4, count)
    angles = np.deg2rad(
        RAIN_SLANT_DEG
        + rng.uniform(-RAIN_SLANT_JITTER_DEG, RAIN_SLANT_JITTER_DEG, count)
    )
    values = rng.uniform(lo, hi, count)

    for x, y, ln, ang, value in zip(xs, ys, lengths, angles, values):
        x2 = int(round(x - np.sin(ang) * ln))
        y2 = int(round(y + np.cos(ang) * ln))
        cv2.line(layer, (int(x), int(y)), (x2, y2), float(value), 1, cv2.LINE_AA)


def apply_rain(image, severity, rng):
    """
    Distant and near rain streaks (soft, semi-transparent) alpha-blended onto a
    darkened, hazy image. Streak colour follows the local scene brightness, so
    drops are not pure white.
    """
    p = RAIN_PARAMS[severity]
    h, w = image.shape[:2]
    scale = h / 720.0
    megapixels = h * w / 1e6

    layer = np.zeros((h, w), dtype=np.float32)
    _draw_streaks(layer, rng, int(p["far"] * megapixels),
                  p["length"] * RAIN_FAR_LENGTH_FACTOR * scale, 0.25, 0.6)
    _draw_streaks(layer, rng, int(p["near"] * megapixels),
                  p["length"] * scale, 0.5, 1.0)

    layer = cv2.GaussianBlur(layer, (0, 0), RAIN_BLUR_SIGMA * scale)
    alpha = np.clip(layer * p["alpha"], 0.0, 1.0)[..., None]

    base = image.astype(np.float32) / 255.0
    base = base * p["darken"]

    ambient = cv2.GaussianBlur(base, (0, 0), 25 * scale)
    base = (1.0 - p["haze"]) * base + p["haze"] * (0.5 * ambient + 0.5 * RAIN_AIRLIGHT_GRAY)

    streak_color = 0.55 * cv2.GaussianBlur(base, (0, 0), 6 * scale) + 0.45
    out = base * (1.0 - alpha) + streak_color * alpha

    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


# ============================================================
# DISPATCH
# ============================================================

def apply_corruption(image, corruption_name, severity, seed):
    # Global seed for imagecorruptions (it uses np.random internally);
    # local generator for the custom corruptions.
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    if corruption_name in STANDARD_CORRUPTIONS:
        return apply_standard_corruption(image, corruption_name, severity)
    if corruption_name == "low_light":
        return apply_low_light(image, severity, rng)
    if corruption_name == "rain":
        return apply_rain(image, severity, rng)
    raise ValueError(f"Unknown corruption: {corruption_name}")


# ============================================================
# IO
# ============================================================

def read_image_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_params_json(output_dir):
    params = {
        "num_severities": NUM_SEVERITIES,
        "standard": {
            "source": "imagecorruptions library",
            "corruptions": list(STANDARD_CORRUPTIONS),
        },
        "low_light": LOW_LIGHT_PARAMS,
        "rain": {
            "per_severity": RAIN_PARAMS,
            "slant_deg": RAIN_SLANT_DEG,
            "slant_jitter_deg": RAIN_SLANT_JITTER_DEG,
            "far_length_factor": RAIN_FAR_LENGTH_FACTOR,
            "blur_sigma_px": RAIN_BLUR_SIGMA,
            "airlight_gray": RAIN_AIRLIGHT_GRAY,
            "note": "near/far = streaks per megapixel; length, blur and haze radii defined for 720 px image height",
        },
        "seed": "int(md5(image_name_corruption_severity)[:8], 16)",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "corruption_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


# ============================================================
# GENERATE
# ============================================================

def generate(image_dir, image_list, output_dir, corruptions, skip_existing, png):
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    image_names = read_image_list(image_list)

    save_params_json(output_dir)

    total_expected = len(image_names) * len(corruptions) * NUM_SEVERITIES
    print(f"Images: {len(image_names)}")
    print(f"Corruptions: {corruptions}")
    print(f"Severity levels: {NUM_SEVERITIES}")
    print(f"Expected corrupted images: {total_expected}")

    counter = 0
    for corruption_name in corruptions:
        for severity in range(1, NUM_SEVERITIES + 1):
            target_dir = output_dir / corruption_name / f"severity_{severity}"
            target_dir.mkdir(parents=True, exist_ok=True)
            print(f"\nGenerating {corruption_name}, severity {severity}")

            for image_name in image_names:
                source_path = image_dir / image_name
                if not source_path.exists():
                    print(f"[WARNING] Missing: {source_path}")
                    continue

                out_name = Path(image_name).with_suffix(".png").name if png else image_name
                output_path = target_dir / out_name
                if skip_existing and output_path.exists():
                    counter += 1
                    continue

                image = np.array(Image.open(source_path).convert("RGB"))
                seed = stable_seed(image_name, corruption_name, severity)
                corrupted = apply_corruption(image, corruption_name, severity, seed)

                if png:
                    Image.fromarray(corrupted).save(output_path)
                else:
                    Image.fromarray(corrupted).save(output_path, quality=100, subsampling=0)

                counter += 1
                if counter % 500 == 0:
                    print(f"{counter}/{total_expected}")

    print("\nCorruption generation finished")
    print(f"Processed: {counter}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Original image folder")
    parser.add_argument("--image-list", required=True, help="Text file with image names")
    parser.add_argument("--output", required=True, help="Output corruption directory")
    parser.add_argument(
        "--corruptions", nargs="+", default=CORRUPTIONS, choices=CORRUPTIONS,
        help="Subset of corruptions to generate (default: all six)",
    )
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip files that already exist (resume an interrupted run)")
    parser.add_argument("--png", action="store_true",
                        help="Save lossless PNG instead of JPEG (file extension changes)")
    args = parser.parse_args()

    generate(
        image_dir=args.images,
        image_list=args.image_list,
        output_dir=args.output,
        corruptions=args.corruptions,
        skip_existing=args.skip_existing,
        png=args.png,
    )