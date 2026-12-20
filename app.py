
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PREMIUM UI DESIGN
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #174d35 0%, transparent 40%),
        radial-gradient(ellipse at 90% 100%, #163d2d 0%, transparent 40%),
        #081811;
    color: #eff8f0;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Hero section */
.hero {
    background: linear-gradient(125deg, #1b6841, #0c3625);
    border: 1px solid rgba(139,222,163,0.3);
    border-radius: 26px;
    padding: 45px;
    margin-bottom: 30px;
    box-shadow: 0 15px 45px rgba(0,0,0,0.25);
}

.hero h1 {
    color: white;
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -1.5px;
}

.hero p {
    color: #c9ead3;
    font-size: 17px;
    line-height: 1.7;
}

.hero-tag {
    display: inline-block;
    background: rgba(180,255,200,0.12);
    border: 1px solid rgba(180,255,200,0.3);
    color: #b9f5c8;
    padding: 7px 15px;
    border-radius: 30px;
    font-size: 13px;
    margin-bottom: 12px;
}

/* Section titles */
.section-title {
    color: #9be6b0;
    font-size: 27px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 20px;
}

/* Information cards */
.info-card {
    background: linear-gradient(145deg, #1f4b34, #112f21);
    border: 1px solid rgba(139,222,163,0.2);
    border-radius: 20px;
    padding: 25px;
    min-height: 145px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

.info-card h3 {
    color: #a9efbb;
    font-size: 21px;
}

.info-card p {
    color: #d2e8d8;
    line-height: 1.7;
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #176b43, #10452e);
    border: 1px solid rgba(146,241,172,0.4);
    border-radius: 23px;
    padding: 30px;
    margin-top: 20px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.2);
}

.result-card h2 {
    color: white;
    font-size: 30px;
}

.result-card h3 {
    color: #b5f5c7;
    font-size: 23px;
}

.result-card p {
    color: #d4efdc;
}

/* Upload section */
div[data-testid="stFileUploader"] {
    background: rgba(28,75,50,0.55);
    border: 1px dashed #78d89b;
    border-radius: 20px;
    padding: 22px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(110deg, #269b5d, #55c77b);
    color: white;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 13px 24px;
    font-size: 16px;
    font-weight: 700;
    box-shadow: 0 6px 20px rgba(36,166,94,0.22);
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #35b76e, #70dc91);
    color: white;
    border-color: #a3efb8;
    transform: translateY(-3px);
}

/* Metrics */
div[data-testid="stMetric"] {
    background: rgba(24,67,44,0.8);
    border: 1px solid rgba(139,222,163,0.2);
    border-radius: 18px;
    padding: 22px;
}

/* Uploaded images */
div[data-testid="stImage"] img {
    border-radius: 18px;
    border: 1px solid rgba(139,222,163,0.2);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102e20, #081a12);
    border-right: 1px solid rgba(139,222,163,0.15);
}

/* Dividers */
hr {
    border-color: rgba(139,222,163,0.18);
}

/* Progress */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #269b5d, #83e5a0);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL CONFIGURATION
# =====================================================

FILE_ID = "19i1cWKDzs03E-tdO84Dr0d8bj7pfpYNM"
MODEL_PATH = "plant_disease_model.keras"

class_names = ["Healthy", "Powdery", "Rust"]

disease_info = {
    "Healthy": {
        "description": "Your leaf was classified as healthy by the AI model.",
        "advice": "Continue regular watering, proper sunlight and routine plant monitoring.",
        "icon": "🟢"
    },
    "Powdery": {
        "description": "The model detected a pattern associated with Powdery Mildew.",
        "advice": "Improve airflow, avoid excessive leaf wetness and monitor affected plants.",
        "icon": "⚪"
    },
    "Rust": {
        "description": "The model detected a pattern associated with Rust disease.",
        "advice": "Remove severely affected leaves where appropriate and avoid overhead watering.",
        "icon": "🟠"
    }
}


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        url = f"https://drive.google.com/uc?id={FILE_ID}"

        with st.spinner("Downloading trained AI model..."):

            output = gdown.download(
                url,
                MODEL_PATH,
                quiet=False
            )

        if output is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                "Model download failed. Check Google Drive sharing permissions."
            )

    model = tf.keras.models.load_model(MODEL_PATH)

    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model output does not match the three configured classes.")

    return model


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🌿 PlantCare AI")

    st.caption("SMART AGRICULTURE TECHNOLOGY")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["🏠 Disease Detection", "ℹ️ About Project"]
    )

    st.markdown("---")

    st.markdown("### Supported Classes")

    st.markdown("🟢 Healthy")
    st.markdown("⚪ Powdery")
    st.markdown("🟠 Rust")

    st.markdown("---")

    st.markdown("### Technology")

    st.caption("TensorFlow • CNN • Python • Streamlit")

    st.markdown("---")

    st.caption("Developed by Atul Raj")


# =====================================================
# HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">

    <div class="hero-tag">
        ✦ AI POWERED AGRICULTURE
    </div>

    <h1>PlantCare AI 🌿</h1>

    <p>
        Intelligent Plant Disease Detection
        <br>
        Protect your plants with the power of Deep Learning.
        Upload a leaf image and discover its health condition.
    </p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL SAFELY
# =====================================================

try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================================
# DISEASE DETECTION
# =====================================================

if page == "🏠 Disease Detection":

    st.markdown(
        '<div class="section-title">🔍 Plant Health Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a clear plant leaf image to analyze its condition."
    )

    col1, col2 = st.columns([1.1, 0.9], gap="large")

    with col1:

        st.markdown("### 📤 Upload Your Leaf")

        uploaded_file = st.file_uploader(
            "Choose a plant leaf image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Your Uploaded Plant Leaf",
                use_container_width=True
            )

        else:

            st.markdown("""
            <div class="info-card">
                <h3>🌱 Ready for Analysis?</h3>
                <p>
                    Upload a leaf photograph to get started.
                    For better results, use a clear image with
                    good lighting and a visible leaf surface.
                </p>
            </div>
            """, unsafe_allow_html=True)

    with col2:

        st.markdown("### 🧠 AI Analysis")

        st.markdown("""
        <div class="info-card">
            <h3>How it works</h3>
            <p>① Upload a plant leaf photograph.</p>
            <p>② CNN model analyzes visual features.</p>
            <p>③ Get the predicted class and confidence.</p>
            <p>④ View class-wise prediction probabilities.</p>
        </div>
        """, unsafe_allow_html=True)

        if uploaded_file:

            if st.button("🔬 Analyze Plant Leaf", use_container_width=True):

                with st.spinner("AI is analyzing your leaf..."):

                    try:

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
                            raise ValueError("Unexpected model output shape.")

                        if not np.all(np.isfinite(probabilities)):
                            raise ValueError("Model returned invalid prediction values.")

                        index = int(np.argmax(probabilities))

                        predicted_class = class_names[index]

                        confidence = float(probabilities[index]) * 100

                        st.session_state["result"] = {
                            "class": predicted_class,
                            "confidence": confidence,
                            "probabilities": probabilities.tolist()
                        }

                    except Exception as e:

                        st.error(f"Prediction failed: {e}")


    # =================================================
    # RESULTS
    # =================================================

    if "result" in st.session_state:

        result = st.session_state["result"]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Detection Results</div>',
            unsafe_allow_html=True
        )

        r1, r2 = st.columns([1, 1], gap="large")

        with r1:

            info = disease_info[result["class"]]

            st.markdown(
                f"""
                <div class="result-card">
                    <p>AI PREDICTION</p>
                    <h2>{info['icon']} {result['class']}</h2>
                    <h3>{result['confidence']:.2f}% Confidence</h3>
                    <p>{info['description']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with r2:

            st.metric(
                "Prediction Confidence",
                f"{result['confidence']:.2f}%"
            )

            st.markdown("### 🌱 Recommended Care")

            st.write(info["advice"])

        st.markdown("### Class-wise Probability")

        for i, name in enumerate(class_names):

            probability = float(result["probabilities"][i])

            st.write(f"**{name}** — {probability * 100:.2f}%")

            st.progress(
                min(max(probability, 0.0), 1.0)
            )

        st.caption(
            "AI predictions are estimates, not definitive diagnoses. "
            "Verify results before taking treatment decisions."
        )

        if st.button("🔄 Analyze Another Leaf"):

            del st.session_state["result"]

            st.rerun()


# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="section-title">About PlantCare AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    PlantCare AI is a Deep Learning-based application
    that classifies plant leaf images into three categories.
    It aims to make preliminary plant health analysis
    accessible through an easy-to-use web interface.
    """)

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="info-card">
            <h3>🧠 Deep Learning</h3>
            <p>CNN-based image classification for plant leaf analysis.</p>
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
            <h3>🌿 Three Classes</h3>
            <p>Healthy, Powdery and Rust classification.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - TensorFlow / Keras
    - Convolutional Neural Networks (CNN)
    - NumPy
    - Pillow
    - Streamlit
    """)

    st.markdown("---")

    st.markdown("### 👨‍💻 Project Developer")

    st.markdown("""
    **Atul Raj**

    Mechatronics & Automation Engineering

    Plant Disease Detection using Deep Learning.
    """)


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    color:#a6c9b0;
    padding:25px;
    line-height:2;
">
    <h3 style="color:#a7e6b5;">🌿 PlantCare AI</h3>

    Intelligent Plant Disease Detection

    <br>

    Built with Python • TensorFlow • Streamlit

    <br>

    <span style="font-size:13px;">
        Developed by Atul Raj | AI for a Greener Future
    </span>
</div>
""", unsafe_allow_html=True)
