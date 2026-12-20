
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="PlantCare AI | Smart Plant Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# PROFESSIONAL AI THEME
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #102A43;
    --green: #14966B;
    --light-green: #E7F5ED;
    --muted: #667085;
    --border: #E4E9EF;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F7FA;
    color: #102A43;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #102A43;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

section[data-testid="stSidebar"] hr {
    border-color: #344B61;
}

/* HERO */

.hero {
    background: linear-gradient(115deg, #102A43, #194A60);
    border-radius: 24px;
    padding: 45px;
    margin-bottom: 30px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 35px rgba(16,42,67,0.12);
}

.hero-tag {
    display: inline-block;
    color: #9AF0C4;
    background: rgba(154,240,196,0.12);
    border: 1px solid rgba(154,240,196,0.3);
    border-radius: 30px;
    padding: 7px 15px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    color: white;
    font-size: 43px;
    font-weight: 800;
    margin: 20px 0 10px 0;
}

.hero p {
    color: #D5E2EC;
    font-size: 16px;
    line-height: 1.8;
}

/* SECTION HEADINGS */

.section-title {
    color: #102A43;
    font-size: 25px;
    font-weight: 800;
    margin-top: 20px;
    margin-bottom: 8px;
}

.subtitle {
    color: #667085;
    font-size: 14px;
    margin-bottom: 22px;
}

/* CARDS */

.card {
    background: white;
    border: 1px solid #E4E9EF;
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 18px;
    box-shadow: 0 5px 20px rgba(16,42,67,0.035);
}

.card h3 {
    color: #102A43;
    font-size: 19px;
    font-weight: 700;
}

.card p {
    color: #667085;
    font-size: 14px;
    line-height: 1.7;
}

/* UPLOAD */

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1.5px dashed #14966B;
    border-radius: 16px;
    padding: 20px;
}

/* BUTTONS */

.stButton > button {
    background: #14966B;
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 12px 22px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #087B55;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(20,150,107,0.2);
}

/* METRICS */

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4E9EF;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stMetricLabel"] {
    color: #667085;
}

/* IMAGE */

div[data-testid="stImage"] img {
    border-radius: 15px;
}

/* PROGRESS */

.stProgress > div > div > div {
    background: #14966B;
}

/* RESULT */

.result-card {
    background: linear-gradient(120deg, #E8F7EE, #F5FBF7);
    border: 1px solid #B8E6C9;
    border-radius: 18px;
    padding: 27px;
    margin: 15px 0;
}

.result-card h2 {
    color: #126B48;
    font-size: 29px;
}

.result-card p {
    color: #475467;
}

/* FOOTER */

.footer {
    text-align: center;
    padding: 25px;
    color: #667085;
    font-size: 13px;
}

hr {
    border-color: #E4E9EF;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL CONFIGURATION
# ==================================================

FILE_ID = "19i1cWKDzs03E-tdO84Dr0d8bj7pfpYNM"
MODEL_PATH = "plant_disease_model.keras"

class_names = ["Healthy", "Powdery", "Rust"]

disease_info = {
    "Healthy": {
        "description": "The model classified this leaf as healthy.",
        "advice": "Maintain proper watering, sunlight and regular plant monitoring.",
        "icon": "🟢"
    },
    "Powdery": {
        "description": "The model detected visual patterns associated with Powdery Mildew.",
        "advice": "Improve airflow, avoid excessive leaf wetness and monitor affected plants.",
        "icon": "⚪"
    },
    "Rust": {
        "description": "The model detected visual patterns associated with Rust disease.",
        "advice": "Monitor affected leaves, remove severely infected foliage where appropriate and avoid overhead watering.",
        "icon": "🟠"
    }
}


# ==================================================
# MODEL LOADING
# ==================================================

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
            raise RuntimeError(
                "Model download failed. Check Google Drive permissions."
            )

    model = tf.keras.models.load_model(MODEL_PATH)

    if model.output_shape[-1] != len(class_names):
        raise ValueError("Unexpected number of model output classes.")

    return model


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 🌿 PlantCare AI")
    st.caption("INTELLIGENT AGRICULTURE PLATFORM")

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        ["🏠 Dashboard", "ℹ️ About Project"]
    )

    st.markdown("---")

    st.markdown("### AI CLASSIFICATION")

    st.markdown("🟢 Healthy")
    st.markdown("⚪ Powdery")
    st.markdown("🟠 Rust")

    st.markdown("---")

    st.markdown("### TECHNOLOGY")

    st.caption("TensorFlow")
    st.caption("Convolutional Neural Network")
    st.caption("Python & Streamlit")

    st.markdown("---")

    st.caption("Developed by Atul Raj")


# ==================================================
# HERO
# ==================================================

st.markdown("""
<div class="hero">

    <span class="hero-tag">
        ✦ ARTIFICIAL INTELLIGENCE PLATFORM
    </span>

    <h1>PlantCare AI 🌿</h1>

    <p>
        Intelligent Plant Health Monitoring & Disease Detection.
        <br>
        Transform leaf images into meaningful AI-powered insights.
    </p>

</div>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL
# ==================================================

try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ==================================================
# DASHBOARD
# ==================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">Plant Health Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a leaf image and let our deep learning model analyze it.</div>',
        unsafe_allow_html=True
    )

    # TOP FEATURE CARDS

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <h3>🧠 AI Powered</h3>
            <p>Deep learning-based image classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
            <h3>⚡ Fast Analysis</h3>
            <p>Get predictions directly from your uploaded image.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
            <h3>🌱 Three Classes</h3>
            <p>Healthy, Powdery and Rust classification.</p>
        </div>
        """, unsafe_allow_html=True)

    # IMAGE ANALYSIS

    st.markdown("## 🔬 Image Analysis")

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:

        st.markdown("""
        <div class="card">
            <h3>Upload Plant Image</h3>
            <p>Choose a clear JPG, JPEG or PNG leaf photograph.</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Leaf Image",
                use_container_width=True
            )

        else:

            st.info("Your uploaded image preview will appear here.")

    with right:

        st.markdown("""
        <div class="card">
            <h3>How AI Analysis Works</h3>
            <p>01 — Upload a plant leaf image.</p>
            <p>02 — CNN model extracts image features.</p>
            <p>03 — Model predicts one of three classes.</p>
            <p>04 — View prediction confidence and class probabilities.</p>
        </div>
        """, unsafe_allow_html=True)

        if uploaded_file:

            if st.button("✦ Analyze Plant Image", use_container_width=True):

                with st.spinner("Analyzing image with AI..."):

                    try:

                        resized = image.resize((224, 224))

                        image_array = np.array(
                            resized,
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
                            raise ValueError("Unexpected model output.")

                        if not np.all(np.isfinite(probabilities)):
                            raise ValueError("Invalid prediction values.")

                        index = int(np.argmax(probabilities))

                        st.session_state["result"] = {
                            "class": class_names[index],
                            "confidence": float(probabilities[index]) * 100,
                            "probabilities": probabilities.tolist()
                        }

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

    # ==================================================
    # PREDICTION RESULTS
    # ==================================================

    if "result" in st.session_state:

        result = st.session_state["result"]

        info = disease_info[result["class"]]

        st.markdown("---")

        st.markdown("## 📊 AI Analysis Report")

        result_left, result_right = st.columns([1, 1])

        with result_left:

            st.markdown(
                f"""
                <div class="result-card">
                    <p>DETECTED CONDITION</p>
                    <h2>{info['icon']} {result['class']}</h2>
                    <p>{info['description']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with result_right:

            st.metric(
                "Model Confidence",
                f"{result['confidence']:.2f}%"
            )

            st.markdown("### Recommended Care")

            st.write(info["advice"])

        st.markdown("### Class Probability Distribution")

        for i, name in enumerate(class_names):

            value = float(result["probabilities"][i])

            st.write(f"**{name}** — {value * 100:.2f}%")

            st.progress(
                min(max(value, 0.0), 1.0)
            )

        st.caption(
            "Predictions are model estimates, not definitive plant diagnoses. "
            "Confidence does not guarantee real-world accuracy."
        )

        if st.button("↻ Analyze Another Image"):

            del st.session_state["result"]

            st.rerun()


# ==================================================
# ABOUT PAGE
# ==================================================

elif page == "ℹ️ About Project":

    st.markdown("## About PlantCare AI")

    st.markdown("""
    <div class="card">
        <h3>Bringing Artificial Intelligence to Agriculture</h3>
        <p>
        PlantCare AI is a deep learning-based plant leaf
        classification application. It analyzes uploaded
        leaf images and predicts their visual condition
        using a trained CNN model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="card">
            <h3>🧠 Deep Learning</h3>
            <p>CNN architecture for image classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="card">
            <h3>⚙️ TensorFlow</h3>
            <p>Model development and inference using Keras.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="card">
            <h3>🌿 Plant Analysis</h3>
            <p>Classification into three configured categories.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    st.write("""
    - Python
    - TensorFlow and Keras
    - Convolutional Neural Networks
    - NumPy
    - Pillow
    - Streamlit
    """)

    st.markdown("### Project Developer")

    st.markdown("""
    **Atul Raj**

    Mechatronics & Automation Engineering

    Plant Disease Detection using Deep Learning.
    """)


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <h3 style="color:#14966B;">🌿 PlantCare AI</h3>
    Intelligent Plant Health Monitoring Platform
    <br>
    Built with Python • TensorFlow • Streamlit
    <br><br>
    Developed by Atul Raj
    <br>
    <span style="font-size:11px;">
        AI for a Greener Future
    </span>
</div>
""", unsafe_allow_html=True)
