"""Streamlit interface for the CIFAR-10 ResNet18 classroom model.

Run from this folder: streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import load_model, predict_image

PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_DIR / "sample_images"

st.set_page_config(page_title="CIFAR-10 Prediction Studio", page_icon="🧠", layout="centered")
st.title("CIFAR-10 Prediction Studio")
st.write("Upload an image or choose a supplied sample to see the model's top predictions.")
st.warning(
    "This classroom model always chooses among ten CIFAR-10 labels. It may give a "
    "misleading result for images outside those categories. Probabilities are not guarantees."
)

@st.cache_resource
def get_model_bundle():
    return load_model()

source = st.radio("Choose input source", ["Upload an image", "Use a sample image"], horizontal=True)
image = None
if source == "Upload an image":
    uploaded = st.file_uploader("Choose a PNG or JPEG", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        try:
            with Image.open(uploaded) as opened:
                opened.verify()
            uploaded.seek(0)
            image = Image.open(uploaded).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("The selected file is not a readable image. Please choose another PNG or JPEG.")
else:
    sample_names = sorted(path.name for path in SAMPLE_DIR.glob("*.png"))
    if sample_names:
        selected_name = st.selectbox("Select a sample", sample_names)
        image = Image.open(SAMPLE_DIR / selected_name).convert("RGB")
    else:
        st.error("No sample images were found in sample_images/.")

if image is not None:
    if image.width > 2048 or image.height > 2048:
        st.error("Please use an image no larger than 2048 × 2048 pixels.")
    else:
        st.image(image, caption=f"Input image · {image.width} × {image.height}", width=320)
        if st.button("Predict", type="primary"):
            try:
                with st.spinner("Loading model and predicting..."):
                    model, preprocessing, class_names = get_model_bundle()
                    predictions = predict_image(image, model, preprocessing, class_names, top_k=3)
                st.subheader("Prediction")
                st.metric("Most likely class", predictions[0]["class_name"], f"{predictions[0]['confidence']:.1%} model probability")
                st.write("Top three predictions")
                st.dataframe(
                    [{"Class": row["class_name"], "Probability": f"{row['confidence']:.1%}"} for row in predictions],
                    hide_index=True,
                    use_container_width=True,
                )
                if predictions[0]["confidence"] < 0.50:
                    st.info("The top probability is below 50%. Treat this result with extra caution.")
            except FileNotFoundError as error:
                st.error(str(error))
            except (RuntimeError, ValueError) as error:
                st.error(f"Prediction could not be completed: {error}")
