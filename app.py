
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Plant Disease Detection 🌿")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.keras")

model = load_model()

class_names = ["Healthy", "Powdery", "Rust"]

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf")

    image = image.resize((224, 224))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    if st.button("Predict"):
        prediction = model.predict(image_array)

        index = np.argmax(prediction[0])

        st.success(f"Prediction: {class_names[index]}")
        st.write(
            f"Confidence: {prediction[0][index]*100:.2f}%"
        )
