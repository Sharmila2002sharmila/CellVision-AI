from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from src.models.predict import load_cellvision_model, predict_image, preprocess_image
from src.visualization.gradcam import make_gradcam_heatmap, overlay_heatmap


st.set_page_config(page_title="CellVision AI", page_icon="CV", layout="wide")


def render_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f7f2ea; color: #16181d; }
        .hero {
            padding: 30px 34px;
            border: 1px solid #e4d8c8;
            border-radius: 8px;
            background: linear-gradient(135deg, rgba(34, 197, 94, .16), rgba(37, 99, 235, .12)), #fffaf3;
            margin-bottom: 22px;
        }
        .hero h1 { font-size: 64px; line-height: .95; margin: 0; letter-spacing: 0; }
        .hero p { color: #667174; font-size: 18px; max-width: 920px; }
        .eyebrow { color: #2563eb !important; text-transform: uppercase; font-weight: 900; font-size: 13px !important; }
        .notice {
            border: 1px solid #e4d8c8;
            border-radius: 8px;
            padding: 14px 16px;
            background: #fffaf3;
            color: #667174;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <section class="hero">
          <p class="eyebrow">Deep Learning / Computer Vision / Healthcare AI</p>
          <h1>CellVision AI</h1>
          <p>Blood cell image classification with EfficientNet/ResNet transfer learning,
          Grad-CAM explainability, augmentation-aware training, and medical image upload workflow.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_prediction(uploaded_file) -> None:
    image = Image.open(uploaded_file)
    prediction = predict_image(image)
    model, config = load_cellvision_model()

    left, right = st.columns([0.9, 1.1])
    with left:
        st.image(image, caption="Uploaded microscopy image", use_container_width=True)
        st.metric("Predicted Cell Type", prediction["class_name"].replace("_", " ").title())
        st.metric("Confidence", f"{prediction['confidence']}%")

    with right:
        predictions = pd.DataFrame(prediction["top_predictions"])
        predictions["class_name"] = predictions["class_name"].str.replace("_", " ").str.title()
        st.plotly_chart(
            px.bar(
                predictions,
                x="confidence",
                y="class_name",
                orientation="h",
                color="confidence",
                color_continuous_scale="Teal",
                title="Top Class Probabilities",
            ),
            use_container_width=True,
        )

    st.subheader("Grad-CAM Explainability")
    try:
        batch = preprocess_image(image, tuple(config["image_size"]))
        heatmap = make_gradcam_heatmap(batch, model)
        display_image = np.asarray(image.convert("RGB").resize(tuple(config["image_size"])))
        overlay = overlay_heatmap(display_image, heatmap)
        st.image(overlay, caption="Grad-CAM heatmap overlay", use_container_width=True)
    except Exception as exc:
        st.info(f"Grad-CAM will be available after training a transfer-learning model. Details: {exc}")


def render_evaluation() -> None:
    st.subheader("Model Evaluation")
    metrics_path = Path("reports/evaluation_metrics.json")
    history_path = Path("reports/training_history.csv")

    if history_path.exists():
        history = pd.read_csv(history_path)
        st.plotly_chart(
            px.line(
                history,
                y=["accuracy", "val_accuracy"],
                color="stage",
                title="Training and Validation Accuracy",
            ),
            use_container_width=True,
        )

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.json(metrics)
    else:
        st.markdown(
            '<div class="notice">Train and evaluate the model to generate confusion matrix and classification metrics.</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    render_styles()
    render_header()

    st.markdown(
        '<div class="notice">Medical safety note: CellVision AI is an educational portfolio project and is not a clinical diagnostic device.</div>',
        unsafe_allow_html=True,
    )

    tab_predict, tab_eval, tab_about = st.tabs(["Image Prediction", "Evaluation", "Project Notes"])

    with tab_predict:
        uploaded = st.file_uploader("Upload a blood cell microscopy image", type=["jpg", "jpeg", "png"])
        if uploaded:
            render_prediction(uploaded)
        else:
            st.info("Upload a cell image to view prediction probabilities and Grad-CAM visualization.")

    with tab_eval:
        render_evaluation()

    with tab_about:
        st.write(
            """
            CellVision AI supports an expanded blood-cell taxonomy including neutrophils,
            lymphocytes, monocytes, eosinophils, basophils, immature granulocytes, platelets,
            and erythroblasts. The training pipeline is designed for transfer learning with
            EfficientNetB0, EfficientNetB3, or ResNet50.
            """
        )


if __name__ == "__main__":
    main()
