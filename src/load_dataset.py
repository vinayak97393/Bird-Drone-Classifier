import tensorflow as tf

DATASET_PATH = "datasets/classification"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"]
)

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"]
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_PATH}/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"]
)

print("Class names:", train_dataset.class_names)
print("Dataset loading completed!")


# Inspect one training batch
for images, labels in train_dataset.take(1):

    print("\nIMAGE BATCH SHAPE:", images.shape)
    print("LABEL BATCH SHAPE:", labels.shape)

    print("\nFIRST 5 LABELS:")
    print(labels[:5].numpy())

    print("\nPIXEL VALUE RANGE:")
    print(images[0].numpy().min(), "to", images[0].numpy().max())