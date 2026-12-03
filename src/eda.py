import os

# Main classification dataset folder
DATASET_PATH = "datasets/classification"

# Dataset splits
splits = ["train", "valid", "test"]

print("BIRD VS DRONE DATASET ANALYSIS")
print("=" * 40)

for split in splits:

    print(f"\n{split.upper()} DATASET")

    for category in ["bird", "drone"]:

        folder_path = os.path.join(
            DATASET_PATH,
            split,
            category
        )

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"{category.capitalize()}: {len(images)} images")