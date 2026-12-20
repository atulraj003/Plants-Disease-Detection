
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿"
)

st.title("Plant Disease Detection 🌿")
st.write("Upload a plant leaf image to detect its disease.")

# Google Drive model details
FILE_ID = "19i1cWKDzs03E-tdO84Dr0d8bj7pfpYNM"
MODEL_PATH = "plant_disease_model.keras"

# Download and load model
@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"

        with st.spinner("Downloading trained model..."):
            output = gdown.download(
                url,
                MODEL_PATH,
                quiet=False,
                fuzzy=True
            )

        if output is None:
            raise RuntimeError("Model download failed. Check Google Drive sharing permissions.")

    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    st.success("Model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Class names
class_names = ["Healthy", "Powdery", "Rust"]

# Upload image
uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf", width=300)

    resized_image = image.resize((224, 224))

    image_array = np.array(resized_image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    if st.button("Predict"):

        prediction = model.predict(image_array)

        index = np.argmax(prediction[0])

        confidence = prediction[0][index] * 100

        st.success(f"Prediction: {class_names[index]}")

        st.write(f"Confidence: {confidence:.2f}%")
