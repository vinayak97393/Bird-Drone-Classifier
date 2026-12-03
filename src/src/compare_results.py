
import pandas as pd
import matplotlib.pyplot as plt

# Model comparison results
results = {
    "Model": [
        "Original CNN",
        "Augmented CNN",
        "MobileNetV2"
    ],
    "Validation Accuracy (%)": [
        69.91,
        64.71,
        98.42
    ],
    "Test Accuracy (%)": [
        74.42,
        None,
        97.67
    ]
}

# Create DataFrame
df = pd.DataFrame(results)

print("\nMODEL COMPARISON REPORT")
print("=" * 60)
print(df.to_string(index=False))

# Save report
df.to_csv("models/model_comparison.csv", index=False)

# Plot validation accuracy
plt.figure(figsize=(9, 5))

plt.bar(
    df["Model"],
    df["Validation Accuracy (%)"]
)

plt.title("Model Validation Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y")

plt.tight_layout()
plt.savefig("models/model_comparison.png")
plt.show()

print("\nComparison report saved successfully!")
