
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Settings
DATASET_PATH = "datasets/classification"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load the best saved MobileNetV2 model
model = tf.keras.models.load_model(
    "models/bird_drone_mobilenet_best.keras"
)

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"],
    shuffle=False
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTEST RESULTS")
print("=" * 40)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Get actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_dataset
])

# Get model predictions
predictions = model.predict(test_dataset)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Bird", "Drone"]
))

# Confusion matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_true, y_pred))
