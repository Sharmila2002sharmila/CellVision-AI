from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.utils.config import load_config


def load_cellvision_model(config_path: str = "configs/model_config.yaml") -> tuple[tf.keras.Model, dict]:
    config = load_config(config_path)
    model_path = Path(config["model_path"])
    if model_path.exists():
        return tf.keras.models.load_model(model_path), config
    return create_demo_model(config), config


def create_demo_model(config: dict) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*tuple(config["image_size"]), 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(len(config["class_names"]), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="CellVisionAI_DemoModel")
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    return model


def preprocess_image(image: Image.Image, image_size: tuple[int, int]) -> np.ndarray:
    image = image.convert("RGB").resize(image_size)
    array = np.asarray(image).astype("float32")
    return np.expand_dims(array, axis=0)


def predict_image(image: Image.Image, config_path: str = "configs/model_config.yaml") -> dict:
    model, config = load_cellvision_model(config_path)
    batch = preprocess_image(image, tuple(config["image_size"]))
    probabilities = model.predict(batch, verbose=0)[0]
    ordered = probabilities.argsort()[::-1]
    top_index = int(ordered[0])
    return {
        "class_name": config["class_names"][top_index],
        "confidence": round(float(probabilities[top_index]) * 100, 2),
        "top_predictions": [
            {
                "class_name": config["class_names"][int(index)],
                "confidence": round(float(probabilities[index]) * 100, 2),
            }
            for index in ordered[:5]
        ],
    }
