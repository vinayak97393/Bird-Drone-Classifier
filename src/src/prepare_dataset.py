
import os
import numpy as np
from PIL import Image

# Dataset location
DATASET_PATH = "datasets/classification"

# Image dimensions
IMG_SIZE = (224, 224)

# Categories and their labels
categories = {
    "bird": 0,
    "drone": 1
}

# Dataset splits
splits = ["train", "valid", "test"]

# Process each dataset split
for split in splits:

    images = []
    labels = []

    print(f"\nProcessing {split} dataset...")

    for category, label in categories.items():

        folder_path = os.path.join(
            DATASET_PATH, split, category
        )

        for image_name in os.listdir(folder_path):

            image_path = os.path.join(folder_path, image_name)

            try:
                # Open image
                image = Image.open(image_path).convert("RGB")

                # Resize image
                image = image.resize(IMG_SIZE)

                # Convert to NumPy array
                image_array = np.array(image)

                # Normalize pixel values
                image_array = image_array / 255.0

                # Store image and label
                images.append(image_array)
                labels.append(label)

            except Exception as e:
                print(f"Error loading {image_name}: {e}")

    # Convert lists into NumPy arrays
    X = np.array(images, dtype=np.float32)
    y = np.array(labels)

    print(f"{split.capitalize()} images shape: {X.shape}")
    print(f"{split.capitalize()} labels shape: {y.shape}")
    print(f"Total images processed: {len(X)}")
