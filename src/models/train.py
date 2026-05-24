from __future__ import annotations

from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.data.pipeline import build_datasets
from src.models.model_factory import build_classifier, unfreeze_for_fine_tuning
from src.utils.config import load_config


def train(data_dir: str = "data/train", config_path: str = "configs/model_config.yaml") -> tf.keras.Model:
    config = load_config(config_path)
    image_size = tuple(config["image_size"])
    class_names = config["class_names"]

    train_ds, val_ds = build_datasets(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=config["batch_size"],
    )

    model = build_classifier(
        class_count=len(class_names),
        image_size=image_size,
        backbone_name=config["backbone"],
        learning_rate=config["learning_rate"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_auc", mode="max"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.35, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint(config["model_path"], save_best_only=True, monitor="val_auc", mode="max"),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=config["epochs"], callbacks=callbacks)

    model = unfreeze_for_fine_tuning(
        model,
        trainable_layers=38,
        learning_rate=config["fine_tune_learning_rate"],
    )
    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config["fine_tune_epochs"],
        callbacks=callbacks,
    )

    save_history(history.history, fine_history.history)
    model.save(config["model_path"])
    return model


def save_history(warmup_history: dict, fine_history: dict) -> None:
    Path("reports").mkdir(parents=True, exist_ok=True)
    combined = pd.DataFrame(warmup_history).assign(stage="frozen_backbone")
    fine = pd.DataFrame(fine_history).assign(stage="fine_tuning")
    pd.concat([combined, fine], ignore_index=True).to_csv("reports/training_history.csv", index=False)


if __name__ == "__main__":
    train()
