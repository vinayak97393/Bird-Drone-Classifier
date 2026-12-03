
import tensorflow as tf

DATASET_PATH = "datasets/classification"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load validation dataset
valid_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"],
    shuffle=False
)

# Load original model
baseline_model = tf.keras.models.load_model(
    "models/bird_drone_cnn.keras"
)

# Load augmented model
augmented_model = tf.keras.models.load_model(
    "models/bird_drone_cnn_augmented.keras"
)

# Evaluate both models
baseline_loss, baseline_accuracy = baseline_model.evaluate(
    valid_dataset,
    verbose=0
)

augmented_loss, augmented_accuracy = augmented_model.evaluate(
    valid_dataset,
    verbose=0
)

print("\nMODEL COMPARISON")
print("=" * 40)

print(f"Baseline Accuracy: {baseline_accuracy * 100:.2f}%")
print(f"Augmented Accuracy: {augmented_accuracy * 100:.2f}%")

print(f"\nBaseline Loss: {baseline_loss:.4f}")
print(f"Augmented Loss: {augmented_loss:.4f}")
