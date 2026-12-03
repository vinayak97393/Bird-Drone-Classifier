
import os
import numpy as np
from PIL import Image

# Dataset location
DATASET_PATH = "datasets/classification"

# Image settings
IMG_SIZE = (224, 224)

# Select one sample image
image_path = os.path.join(
    DATASET_PATH,
    "train",
    "bird",
    os.listdir(os.path.join(DATASET_PATH, "train", "bird"))[0]
)

# Open image
image = Image.open(image_path)

print("ORIGINAL IMAGE")
print("Dimensions:", image.size)

# Resize image
resized_image = image.resize(IMG_SIZE)

print("\nAFTER RESIZING")
print("Dimensions:", resized_image.size)

# Convert image into NumPy array
image_array = np.array(resized_image)

print("\nNUMPY ARRAY")
print("Shape:", image_array.shape)
print("Pixel value range:", image_array.min(), "to", image_array.max())

# Normalize pixel values
normalized_image = image_array / 255.0

print("\nAFTER NORMALIZATION")
print("Pixel value range:", normalized_image.min(), "to", normalized_image.max())
