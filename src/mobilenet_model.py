
import tensorflow as tf
from tensorflow.keras import layers

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build our classification model
inputs = layers.Input(shape=(224, 224, 3))

# MobileNetV2 preprocessing
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

# Extract image features
x = base_model(x, training=False)

# Convert feature maps into a vector
x = layers.GlobalAveragePooling2D()(x)

# Add our own classification layer
x = layers.Dense(128, activation="relu")(x)

# Two output classes: Bird and Drone
outputs = layers.Dense(2, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
