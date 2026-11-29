import json
from pathlib import Path
from collections import Counter

LABEL_DIR = Path(
    r"datasets/bdd100k/labels/val"
)

category_counter = Counter()
box_counter = 0
label_counter = 0

json_files = list(LABEL_DIR.glob("*.json"))

print("JSON files:", len(json_files))

for json_path in json_files:

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("frames", [])

    if not frames:
        continue

    objects = frames[0].get("objects", [])

    for obj in objects:

        label_counter += 1

        category = obj.get(
            "category",
            "MISSING_CATEGORY"
        )

        category_counter[category] += 1

        if obj.get("box2d") is not None:
            box_counter += 1


print("\nTotal labels:", label_counter)
print("Labels with box2d:", box_counter)

print("\nCategories:")
for category, count in category_counter.most_common():
    print(f"{category:20s} {count}")