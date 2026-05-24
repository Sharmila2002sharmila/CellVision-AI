from __future__ import annotations

import tensorflow as tf

from src.data.pipeline import augmentation_pipeline


def build_classifier(
    class_count: int,
    image_size: tuple[int, int] = (224, 224),
    backbone_name: str = "efficientnetb0",
    learning_rate: float = 3e-4,
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*image_size, 3), name="blood_cell_image")
    augmented = augmentation_pipeline()(inputs)

    backbone = create_backbone(backbone_name, image_size)
    backbone.trainable = False
    features = backbone(augmented, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(features)
    features = tf.keras.layers.BatchNormalization(name="feature_norm")(features)
    features = tf.keras.layers.Dropout(0.35, name="regularization_dropout")(features)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="cell_type")(features)

    model = tf.keras.Model(inputs, outputs, name="CellVisionAI")
    compile_model(model, learning_rate)
    return model


def create_backbone(backbone_name: str, image_size: tuple[int, int]) -> tf.keras.Model:
    name = backbone_name.lower()
    kwargs = {
        "include_top": False,
        "weights": "imagenet",
        "input_shape": (*image_size, 3),
    }

    if name == "resnet50":
        return tf.keras.applications.ResNet50(**kwargs)
    if name == "efficientnetb3":
        return tf.keras.applications.EfficientNetB3(**kwargs)
    return tf.keras.applications.EfficientNetB0(**kwargs)


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top_3_accuracy"),
            tf.keras.metrics.AUC(name="auc", multi_label=True),
        ],
    )


def unfreeze_for_fine_tuning(model: tf.keras.Model, trainable_layers: int = 35, learning_rate: float = 3e-5) -> tf.keras.Model:
    backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    backbone.trainable = True

    for layer in backbone.layers[:-trainable_layers]:
        layer.trainable = False

    compile_model(model, learning_rate)
    return model
