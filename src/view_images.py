
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dataset location
DATASET_PATH = "datasets/classification"

# Select images
categories = ["bird", "drone"]
split = "train"

# Create display area
plt.figure(figsize=(12, 8))

for row, category in enumerate(categories):

    folder_path = os.path.join(
        DATASET_PATH, split, category
    )

    # Get image filenames
    image_files = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    # Select 4 random images
    selected_images = random.sample(image_files, 4)

    for col, image_name in enumerate(selected_images):

        image_path = os.path.join(folder_path, image_name)

        # Open image
        image = Image.open(image_path)

        # Display image
        plt.subplot(2, 4, row * 4 + col + 1)
        plt.imshow(image)
        plt.title(category.capitalize())
        plt.axis("off")

plt.tight_layout()
plt.show()
