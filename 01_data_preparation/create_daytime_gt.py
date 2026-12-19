import pandas as pd

IMAGE_LIST = "data/bdd100k_main_daytime_1250_images.txt"
INPUT_GT = "data/bdd100k_main_2000_gt.csv"
OUTPUT_GT = "data/bdd100k_main_daytime_1250_gt.csv"


with open(IMAGE_LIST, "r", encoding="utf-8") as f:
    daytime_images = {
        line.strip()
        for line in f
        if line.strip()
    }

gt = pd.read_csv(INPUT_GT)

filtered = gt[
    gt["image"].isin(daytime_images)
].copy()

filtered.to_csv(
    OUTPUT_GT,
    index=False
)

print("=" * 60)
print("Daytime ground-truth file created")
print("=" * 60)

print(f"Daytime images : {len(daytime_images)}")
print(f"GT boxes       : {len(filtered)}")
print(f"Saved to       : {OUTPUT_GT}")

print("\nBoxes per class:")
print(
    filtered["class_name"]
    .value_counts()
    .sort_index()
)