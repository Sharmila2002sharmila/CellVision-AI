from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf


def make_gradcam_heatmap(
    image_batch: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: str | None = None,
    prediction_index: int | None = None,
) -> np.ndarray:
    conv_layer = find_last_conv_layer(model, last_conv_layer_name)
    grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.output])

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch)
        if prediction_index is None:
            prediction_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, prediction_index]

    gradients = tape.gradient(class_channel, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    heatmap = cv2.resize(heatmap, (image_rgb.shape[1], image_rgb.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return np.uint8(heatmap * alpha + image_rgb * (1 - alpha))


def find_last_conv_layer(model: tf.keras.Model, preferred_name: str | None = None) -> tf.keras.layers.Layer:
    if preferred_name:
        return model.get_layer(preferred_name)

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for nested_layer in reversed(layer.layers):
                if len(nested_layer.output_shape) == 4:
                    return nested_layer
        if hasattr(layer, "output_shape") and len(layer.output_shape) == 4:
            return layer

    raise ValueError("No convolutional layer found for Grad-CAM.")
