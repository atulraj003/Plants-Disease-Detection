
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="PlantCare AI | Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071b13, #102d20, #0b2017);
    color: #f1f8f3;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #164e35, #26734b);
    padding: 40px;
    border-radius: 22px;
    margin-bottom: 30px;
    border: 1px solid #3d8b60;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #d5efdc;
    font-size: 17px;
}

.section-title {
    color: #a7e8b7;
    font-size: 25px;
    font-weight: 700;
    margin-top: 20px;
}

.info-card {
    background: #163a29;
    border: 1px solid #326447;
    border-radius: 16px;
    padding: 22px;
    min-height: 135px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #b7efc4;
    font-size: 20px;
}

.info-card p {
    color: #d6e9dc;
    font-size: 15px;
}

.result-card {
    background: linear-gradient(120deg, #164e35, #205f40);
    border: 1px solid #62a879;
    border-radius: 18px;
    padding: 28px;
    margin-top: 20px;
}

.result-card h2 {
    color: #ffffff;
}

.stButton > button {
    background: linear-gradient(90deg, #239653, #43b66c);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-size: 17px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    background: #52c77d;
    color: white;
    border: none;
    transform: translateY(-2px);
}

div[data-testid="stFileUploader"] {
    background: #163a29;
    border: 1px dashed #66b77e;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stMetric"] {
    background: #163a29;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #326447;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL CONFIGURATION ----------------

FILE_ID = "19i1cWKDzs03E-tdO84Dr0d8bj7pfpYNM"
MODEL_PATH = "plant_disease_model.keras"

class_names = ["Healthy", "Powdery", "Rust"]

disease_info = {
    "Healthy": "Your uploaded leaf appears healthy. No disease was detected by the model.",
    "Powdery": "Powdery mildew is a fungal disease that can cause white powder-like patches on leaves.",
    "Rust": "Rust disease is a fungal infection that can produce orange, yellow or brown spots on leaves."
}


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        url = f"https://drive.google.com/uc?id={FILE_ID}"

        with st.spinner("Downloading AI model..."):

            output = gdown.download(
                url,
                MODEL_PATH,
                quiet=False
            )

        if output is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model download failed. Check Google Drive permissions.")

    return tf.keras.models.load_model(MODEL_PATH)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🌿 PlantCare AI")

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        ["Disease Detection", "About Project"]
    )

    st.markdown("---")

    st.markdown("### Supported Classes")

    st.markdown("🟢 Healthy")
    st.markdown("⚪ Powdery Mildew")
    st.markdown("🟠 Rust")

    st.markdown("---")

    st.caption("AI-powered Plant Disease Detection")


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>🌿 PlantCare AI</h1>
    <p>Intelligent Plant Disease Detection Using Deep Learning</p>
    <p>Upload a leaf image and let AI analyze its health.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ---------------- DISEASE DETECTION PAGE ----------------

if page == "Disease Detection":

    st.markdown(
        '<div class="section-title">🔍 Analyze Your Plant</div>',
        unsafe_allow_html=True
    )

    st.write("Upload a clear image of a plant leaf to get a prediction.")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:

        st.markdown("### 📤 Upload Leaf Image")

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

        else:

            st.info("Upload a JPG, JPEG or PNG image to begin.")

    with col2:

        st.markdown("### 🌱 AI Prediction")

        st.markdown("""
        <div class="info-card">
            <h3>How it works</h3>
            <p>1. Upload a plant leaf image.</p>
            <p>2. Our trained CNN model analyzes the image.</p>
            <p>3. Get the predicted disease and confidence score.</p>
        </div>
        """, unsafe_allow_html=True)

        if uploaded_file:

            if st.button("🔬 Detect Plant Disease"):

                with st.spinner("Analyzing your plant leaf..."):

                    resized_image = image.resize((224, 224))

                    image_array = np.array(
                        resized_image,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    prediction = model.predict(
                        image_array,
                        verbose=0
                    )

                    probabilities = prediction[0]

                    if len(probabilities) != len(class_names):
                        st.error("Model output does not match the three configured classes.")
                        st.stop()

                    index = np.argmax(probabilities)

                    predicted_class = class_names[index]

                    confidence = float(probabilities[index]) * 100

                    st.session_state["result"] = {
                        "class": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities.tolist()
                    }

    # ---------------- RESULT SECTION ----------------

    if "result" in st.session_state:

        result = st.session_state["result"]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Analysis Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.markdown(
                f"""
                <div class="result-card">
                    <h2>🌿 {result['class']}</h2>
                    <p>Predicted Plant Condition</p>
                    <h3>{result['confidence']:.2f}% Confidence</h3>
                </div>
                """,
                unsafe_allow_html=True
            )

        with result_col2:

            st.metric(
                "Prediction Confidence",
                f"{result['confidence']:.2f}%"
            )

            st.write(disease_info[result["class"]])

        st.markdown("### Class-wise Probability")

        for i, name in enumerate(class_names):

            probability = result["probabilities"][i]

            st.write(f"**{name}** — {probability * 100:.2f}%")

            st.progress(
                min(max(float(probability), 0.0), 1.0)
            )

        st.caption(
            "Note: Predictions are model estimates and should be verified "
            "before making plant treatment decisions."
        )

        if st.button("🔄 Analyze Another Image"):

            del st.session_state["result"]

            st.rerun()


# ---------------- ABOUT PROJECT PAGE ----------------

elif page == "About Project":

    st.markdown(
        '<div class="section-title">About PlantCare AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    PlantCare AI is a deep learning-based application designed
    to identify plant leaf conditions through image classification.
    """)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 Deep Learning</h3>
            <p>Uses a trained CNN model for image classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>⚙️ TensorFlow</h3>
            <p>Built using TensorFlow and Keras.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>🌱 Three Classes</h3>
            <p>Healthy, Powdery and Rust.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - TensorFlow / Keras
    - NumPy
    - Pillow
    - Streamlit
    - Deep Learning / CNN
    """)

    st.markdown("---")

    st.markdown("### Project Developer")

    st.markdown("""
    **Atul Raj**

    Plant Disease Detection using Deep Learning.
    """)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#9dbca7; padding:15px;">
        🌿 PlantCare AI | Powered by Deep Learning
        <br>
        Built with Python, TensorFlow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
