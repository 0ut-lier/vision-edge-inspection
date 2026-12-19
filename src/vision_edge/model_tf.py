"""TensorFlow / Keras parity architecture and TFLite/ONNX export helper.

Install optional TensorFlow dependencies (`pip install -e ".[tf]"`) to run TF training & export alongside PyTorch.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np


def build_keras_edge_cnn(num_classes: int = 4, image_size: int = 64):
    import tensorflow as tf  # type: ignore[import-not-found]

    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="rgb_input")
    x = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv2D(64, 3, strides=1, padding="same", use_bias=False, name="last_conv")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, name="logits")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="edge_inspection_cnn_tf")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def export_tflite_int8(model, calibration_images_nhwc: np.ndarray, output_path: Path) -> Path:
    import tensorflow as tf  # type: ignore[import-not-found]

    def rep_dataset():
        for i in range(min(100, len(calibration_images_nhwc))):
            yield [calibration_images_nhwc[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_dataset
    tflite_bytes = converter.convert()
    output_path.write_bytes(tflite_bytes)
    return output_path
