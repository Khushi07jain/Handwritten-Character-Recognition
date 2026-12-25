import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

st.set_page_config(
    page_title="NeuroWrite | AI Recognition",
    page_icon="✍️",
    layout="wide"
)

# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/character_model.keras")

model = load_model()

# ---------------- CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0b1020, #17132d, #101827);
    color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.hero {
    padding: 35px;
    border-radius: 24px;
    background: linear-gradient(120deg, #312e81, #6d28d9, #4338ca);
    margin-bottom: 30px;
    border: 1px solid rgba(255,255,255,0.15);
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: white;
    margin-bottom: 8px;
}

.hero p {
    color: #ddd6fe;
    font-size: 16px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    margin: 20px 0;
    color: #e9d5ff;
}

.card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    padding: 24px;
    border-radius: 18px;
    margin-bottom: 20px;
}

.metric-label {
    color: #a5b4fc;
    font-size: 14px;
}

.metric-value {
    font-size: 38px;
    font-weight: 800;
    color: #c4b5fd;
}

div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 14px;
    font-weight: 700;
    font-size: 16px;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #6d28d9, #4338ca);
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04);
    padding: 20px;
    border: 1px dashed #8b5cf6;
    border-radius: 15px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- PREPROCESSING ----------------

def preprocess_image(image):

    image = np.array(image.convert("L"))
    image = cv2.GaussianBlur(image, (5, 5), 0)

    _, thresh = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)
    digit = thresh[y:y+h, x:x+w]

    scale = 20.0 / max(w, h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    digit = cv2.resize(digit, (new_w, new_h))

    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = digit

    processed = canvas.astype("float32") / 255.0
    processed = processed.reshape(1, 28, 28, 1)

    return processed, canvas


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>✍️ NeuroWrite AI</h1>
    <p>Intelligent Handwritten Digit Recognition System</p>
    <p>Powered by Deep Learning & Convolutional Neural Networks</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## ✨ NeuroWrite AI")
    st.write("AI-Powered Recognition")
    st.divider()

    st.markdown("### Model Information")
    st.write("Architecture: CNN")
    st.write("Dataset: MNIST")
    st.write("Input Size: 28 × 28")
    st.write("Classes: 0–9")

    st.divider()
    st.caption("Built with Python, TensorFlow & Streamlit")

# ---------------- MAIN CONTENT ----------------

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="section-title">📤 Upload Your Image</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a handwritten digit image",
        type=["png", "jpg", "jpeg"]
    )

    st.caption("Supported formats: PNG, JPG, JPEG")
    st.caption("Upload one clearly written digit (0–9).")

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width=280)

    st.markdown('</div>', unsafe_allow_html=True)

    predict_button = st.button("✨  Analyze Handwriting")

with right:
    st.markdown('<div class="section-title">🧠 AI Prediction</div>',
                unsafe_allow_html=True)

    if uploaded_file and predict_button:

        result = preprocess_image(image)

        if result is None:
            st.error("No digit detected. Try another image.")

        else:
            processed_image, display_image = result

            with st.spinner("AI is analyzing your handwriting..."):

                prediction = model.predict(
                    processed_image, verbose=0
                )

            predicted_digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction) * 100)

            st.markdown(f"""
            <div class="card">
                <div class="metric-label">PREDICTED DIGIT</div>
                <div class="metric-value">{predicted_digit}</div>
                <br>
                <div class="metric-label">MODEL CONFIDENCE</div>
                <div class="metric-value">{confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(int(round(confidence)))

            st.markdown("### Processed Image")
            st.image(display_image, width=180, clamp=True)

    else:
        st.markdown("""
        <div class="card">
            <h3>Waiting for Input</h3>
            <p style="color:#a5b4fc;">
            Upload your handwritten digit and click Analyze Handwriting
            to see the AI prediction here.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.markdown("""
<br><br>
<hr>
<center>
<p style="color:#94a3b8;">
NeuroWrite AI | Deep Learning Project | Built with ❤️
</p>
</center>
""", unsafe_allow_html=True) 