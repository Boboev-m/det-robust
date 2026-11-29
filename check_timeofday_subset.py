import json
from collections import Counter
from pathlib import Path

IMAGE_LIST = Path("data/bdd100k_main_2000_images.txt")

# Change this path if your BDD100K validation label JSON is elsewhere.
BDD_JSON = Path(
    r"datasets/bdd100k_labels_images_val.json/bdd100k_labels_images_val.json"
)

with open(IMAGE_LIST, "r", encoding="utf-8") as f:
    selected_images = {
        line.strip()
        for line in f
        if line.strip()
    }

with open(BDD_JSON, "r", encoding="utf-8") as f:
    annotations = json.load(f)

counts = Counter()
found = 0

for item in annotations:
    name = item.get("name")

    if name not in selected_images:
        continue

    found += 1

    attributes = item.get("attributes", {})
    timeofday = attributes.get("timeofday", "unknown")

    counts[timeofday] += 1

print("=" * 50)
print("BDD100K frozen 2,000-image subset")
print("=" * 50)

print(f"Images in subset list : {len(selected_images)}")
print(f"Images found in JSON  : {found}")
print()

for key, value in sorted(counts.items()):
    percentage = value / len(selected_images) * 100
    print(f"{key:15s}: {value:4d}  ({percentage:6.2f}%)")

missing = len(selected_images) - found

if missing:
    print()
    print(f"WARNING: {missing} images were not found in the JSON.")