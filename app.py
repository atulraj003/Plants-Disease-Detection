
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("Plant Disease Detection 🌿")
st.write("Upload a plant leaf image to detect its disease.")

# Google Drive model details
FILE_ID = "19i1cWKDzs03E-tdO84Dr0d8bj7pfpYNM"
MODEL_PATH = "plant_disease_model.keras"

# Download and load model
@st.cache_resource
def load_model():

    # Download model if it doesn't exist
    if not os.path.exists(MODEL_PATH):

        url = f"https://drive.google.com/uc?id={FILE_ID}"

        with st.spinner("Downloading trained model... Please wait."):

            output = gdown.download(
                url,
                MODEL_PATH,
                quiet=False
            )

        if output is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                "Model download failed. Check Google Drive sharing permissions."
            )

    # Load trained model
    model = tf.keras.models.load_model(MODEL_PATH)

    return model


# Load model safely
try:
    model = load_model()
    st.success("Model loaded successfully! ✅")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# Class names
class_names = ["Healthy", "Powdery", "Rust"]


# Image upload
uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)


# Prediction
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        width=300
    )

    if st.button("Predict Disease 🌱"):

        with st.spinner("Analyzing leaf image..."):

            # Resize image
            resized_image = image.resize((224, 224))

            # Convert image to array
            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Model prediction
            prediction = model.predict(image_array)

            # Get predicted class
            index = np.argmax(prediction[0])

            confidence = prediction[0][index] * 100

            # Display result
            st.success(
                f"Prediction: {class_names[index]}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            # Display all class probabilities
            st.subheader("Prediction Details")

            for i, name in enumerate(class_names):

                st.write(
                    f"{name}: {prediction[0][i] * 100:.2f}%"
                )

                st.progress(
                    float(prediction[0][i])
                )
