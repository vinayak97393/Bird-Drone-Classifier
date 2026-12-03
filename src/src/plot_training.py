import pickle
import matplotlib.pyplot as plt

# Load training history
with open("models/training_history.pkl", "rb") as file:
    history = pickle.load(file)

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig("models/accuracy_graph.png")
plt.show()

# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig("models/loss_graph.png")
plt.show()