
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RiceGuard AI | Disease Detection",
    page_icon="🌾",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F5F8F5;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #123D2A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #174D32;
}

.subtitle {
    color: #718078;
    font-size: 16px;
}

.section-title {
    color: #174D32;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
}

.result-card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #E0EAE2;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

.result-label {
    color: #718078;
    font-size: 14px;
}

.result-value {
    color: #174D32;
    font-size: 28px;
    font-weight: 800;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E0EAE2;
}

.stButton button {
    background-color: #1C7545;
    color: white;
    border-radius: 9px;
    border: none;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

.stButton button:hover {
    background-color: #145C35;
    color: white;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED CNN MODEL
# --------------------------------------------------

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(
        "model/rice_disease_cnn.keras"
    )


@st.cache_data
def load_class_names():
    with open("model/class_names.json", "r") as file:
        names = json.load(file)

    if isinstance(names, dict):
        return [
            names[str(i)] if str(i) in names else names[i]
            for i in range(len(names))
        ]

    return names


model = load_cnn_model()
class_names = load_class_names()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🌾 RiceGuard AI")

    st.markdown("---")

    st.markdown("### Dashboard")

    st.markdown("🏠 Disease Detection")

    st.markdown("🧠 CNN Model")

    st.markdown("📊 Prediction Analysis")

    st.markdown("---")

    st.markdown("### About the System")

    st.write(
        "An AI-powered rice leaf disease "
        "classification system using a "
        "Convolutional Neural Network (CNN)."
    )

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Architecture:** CNN from scratch")

    st.write("**Input Size:** 224 × 224")

    st.write("**Classes:** 10")

    st.write("**Test Accuracy:** 78.85%")

    st.markdown("---")

    st.caption("RiceGuard AI | Academic Project")


# --------------------------------------------------
# MAIN DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🌾 Rice Leaf Disease Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent rice leaf disease classification using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# --------------------------------------------------
# TOP METRICS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Detection Categories", "10")

with col2:
    st.metric("CNN Test Accuracy", "78.85%")

with col3:
    st.metric("Image Input Size", "224 × 224")


st.markdown("---")


# --------------------------------------------------
# IMAGE UPLOAD SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📷 Upload Rice Leaf Image</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a clear rice leaf photograph to analyse its health condition."
)

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Rice Leaf",
            use_container_width=True
        )

with right_col:

    st.markdown("### 🔍 Image Analysis")

    if uploaded_file is None:

        st.info(
            "Please upload a rice leaf image to begin the analysis."
        )

    else:

        st.success("Image uploaded successfully!")

        st.write("**Image format:**", image.format or "RGB image")

        st.write("**Image dimensions:**", image.size)

        st.write("**Supported format:** JPG, JPEG, PNG")

        predict_button = st.button(
            "🔍 Predict Disease",
            use_container_width=True
        )

        if predict_button:

            with st.spinner("CNN model is analysing the image..."):

                # Image preprocessing
                resized_image = image.resize((224, 224))

                image_array = np.array(
                    resized_image
                ).astype("float32") / 255.0

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # CNN prediction
                predictions = model.predict(
                    image_array,
                    verbose=0
                )

                probabilities = predictions[0]

                predicted_index = np.argmax(probabilities)

                predicted_disease = class_names[predicted_index]

                confidence = float(
                    probabilities[predicted_index] * 100
                )

                # Store prediction results
                st.session_state["prediction"] = {
                    "disease": predicted_disease,
                    "confidence": confidence,
                    "probabilities": probabilities.tolist(),
                    "image": uploaded_file.getvalue()
                }


# --------------------------------------------------
# DISPLAY PREDICTION RESULTS
# --------------------------------------------------

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    # Show results only for the currently uploaded image
    if (
        uploaded_file is not None
        and result["image"] == uploaded_file.getvalue()
    ):

        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Disease Prediction Results</div>',
            unsafe_allow_html=True
        )

        disease = result["disease"]
        confidence = result["confidence"]

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.markdown(
                '<div class="result-card">'
                '<div class="result-label">Predicted Disease</div>'
                f'<div class="result-value">{disease.replace("_", " ").title()}</div>'
                '</div>',
                unsafe_allow_html=True
            )

        with result_col2:

            st.markdown(
                '<div class="result-card">'
                '<div class="result-label">Prediction Confidence</div>'
                f'<div class="result-value">{confidence:.2f}%</div>'
                '</div>',
                unsafe_allow_html=True
            )

        st.write("")

        # Healthy / Disease status
        if disease.lower() == "healthy":

            st.success(
                "🌿 The CNN model classified this leaf as Healthy."
            )

        else:

            st.warning(
                f"⚠️ The CNN model detected: "
                f"{disease.replace('_', ' ').title()}"
            )

        # Confidence progress
        st.markdown("### Confidence Level")

        st.progress(confidence / 100)

        st.write(f"Model confidence: **{confidence:.2f}%**")

        # All class probabilities
        st.markdown("---")

        st.markdown("### 📈 Probability Distribution")

        probability_df = pd.DataFrame({
            "Disease": [
                name.replace("_", " ").title()
                for name in class_names
            ],
            "Probability (%)": [
                round(float(p) * 100, 2)
                for p in result["probabilities"]
            ]
        })

        probability_df = probability_df.sort_values(
            by="Probability (%)",
            ascending=False
        )

        st.bar_chart(
            probability_df.set_index("Disease")
        )

        st.markdown("### Detailed Prediction Scores")

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<center style='color:gray;'>"
    "RiceGuard AI | Rice Leaf Disease Detection System"
    "<br>Powered by a Custom CNN Architecture"
    "</center>",
    unsafe_allow_html=True
)
