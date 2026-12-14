"""Generate the three noise types that were NOT used in noise-augmented training
(shot, impulse, speckle) with the same imagecorruptions library, the same severities
(1-5), the same name-derived seed and the same JPEG quality (95) as the Gaussian-noise
images of the main benchmark. Output layout: <output>/<corruption>/severity_N/<image>."""
import argparse, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from imagecorruptions import corrupt

TYPES = ["shot_noise", "impulse_noise", "speckle_noise"]

def stable_seed(image_name, corruption, severity):
    text = f"{image_name}_{corruption}_{severity}"
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--image-list", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--corruptions", nargs="+", default=TYPES, choices=TYPES)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--quality", type=int, default=95)
    a = ap.parse_args()
    names = [l.strip() for l in open(a.image_list, encoding="utf-8") if l.strip()]
    root, out = Path(a.images), Path(a.output)
    n = 0
    for c in a.corruptions:
        for s in range(1, 6):
            d = out / c / f"severity_{s}"; d.mkdir(parents=True, exist_ok=True)
            print(f"{c} severity {s}")
            for name in names:
                dst = d / name
                if a.skip_existing and dst.exists():
                    continue
                src = root / name
                if not src.exists():
                    print("[WARNING] missing", src); continue
                img = np.array(Image.open(src).convert("RGB"))
                np.random.seed(stable_seed(name, c, s))
                Image.fromarray(corrupt(img, corruption_name=c, severity=s)).save(dst, quality=a.quality)
                n += 1
    print("done", n)

if __name__ == "__main__":
    main()
