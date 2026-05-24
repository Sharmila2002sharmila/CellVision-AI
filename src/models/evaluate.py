from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data.pipeline import build_datasets
from src.utils.config import load_config


def evaluate(data_dir: str = "data/test", config_path: str = "configs/model_config.yaml") -> dict:
    config = load_config(config_path)
    model = tf.keras.models.load_model(config["model_path"])
    _, test_ds = build_datasets(data_dir, tuple(config["image_size"]), config["batch_size"], validation_split=0.01)

    y_true = []
    y_pred = []
    y_prob = []

    for images, labels in test_ds:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(probabilities, axis=1))
        y_prob.extend(probabilities.tolist())

    report = classification_report(
        y_true,
        y_pred,
        target_names=config["class_names"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()
    metrics = {"classification_report": report, "confusion_matrix": matrix}

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(y_prob, columns=config["class_names"]).to_csv("reports/prediction_probabilities.csv", index=False)
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
