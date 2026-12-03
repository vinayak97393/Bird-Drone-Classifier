
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Bird vs Drone Classifier",
    page_icon="🦅",
    layout="centered"
)

# Application title
st.title("🦅 Bird vs Drone Classifier")
st.write(
    "Upload an aerial image and let the AI model "
    "identify whether it contains a Bird or a Drone."
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/bird_drone_mobilenet_best.keras"
    )

model = load_model()

# Image upload
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Display image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Resize image
    image = image.resize((224, 224))

    # Convert image to NumPy array
    image_array = np.array(image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Make prediction
    prediction = model.predict(image_array, verbose=0)

    # Get predicted class
    predicted_class = np.argmax(prediction[0])

    # Get confidence
    confidence = np.max(prediction[0]) * 100

    # Display result
    if predicted_class == 0:
        st.success("Prediction: BIRD 🦅")
    else:
        st.success("Prediction: DRONE 🚁")

    st.write(f"Confidence: {confidence:.2f}%")

    # Display class probabilities
    st.subheader("Prediction Probabilities")

    st.write(f"Bird: {prediction[0][0] * 100:.2f}%")
    st.progress(float(prediction[0][0]))

    st.write(f"Drone: {prediction[0][1] * 100:.2f}%")
    st.progress(float(prediction[0][1]))
