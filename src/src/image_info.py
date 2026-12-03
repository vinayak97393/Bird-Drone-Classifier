
import os
from PIL import Image

# Dataset location
DATASET_PATH = "datasets/classification"

# Select categories
categories = ["bird", "drone"]

# Use training dataset
split = "train"

print("IMAGE DIMENSION ANALYSIS")
print("=" * 40)

for category in categories:

    folder_path = os.path.join(
        DATASET_PATH, split, category
    )

    image_files = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    # Select the first image
    image_path = os.path.join(folder_path, image_files[0])

    # Open image
    image = Image.open(image_path)

    print(f"\nCategory: {category.capitalize()}")
    print(f"Image name: {image_files[0]}")
    print(f"Image dimensions: {image.size}")
    print(f"Image format: {image.format}")

