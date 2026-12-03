import os

import tensorflow as tf
from cnn_model import model
import os

# Dataset location
DATASET_PATH = "datasets/classification"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"]
)

# Load validation dataset
valid_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"]
)

# Create models folder if it doesn't exist
import os
os.makedirs("models", exist_ok=True)

# Train the CNN
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=10
)

# Save training history
import pickle

with open("models/training_history_augmented.pkl", "wb") as file:
    pickle.dump(history.history, file)

print("Training history saved successfully!")

# Save trained model
model.save("models/bird_drone_cnn_augmented.keras")

print("Model saved successfully!")