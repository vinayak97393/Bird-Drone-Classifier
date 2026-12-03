
import tensorflow as tf
import os
import pickle

from mobilenet_model import model

# Dataset settings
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
    class_names=["bird", "drone"],
    shuffle=False
)

# Create models folder
os.makedirs("models", exist_ok=True)

# Early stopping callback
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# Train MobileNetV2
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=10,
    callbacks=[early_stopping]
)

# Save training history
with open("models/mobilenet_history_best.pkl", "wb") as file:
    pickle.dump(history.history, file)

# Save best model weights
model.save("models/bird_drone_mobilenet_best.keras")

print("\nBest MobileNetV2 model saved!")
print("Training history saved successfully!")

