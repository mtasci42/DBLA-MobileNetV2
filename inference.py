"""Minimal inference example for the pretrained DBLA-MobileNetV2 model.

Usage:
    python inference.py path/to/leaf.jpg [--model models/dbla_rice_model.keras]

Preprocessing (identical to training):
    RGB image -> resize to 224x224 -> keras.applications.mobilenet_v2.preprocess_input
    (pixel values scaled from [0, 255] to [-1, 1]).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)


def load_class_names(path=ROOT / "class_names.json"):
    # Alphabetical folder order, as produced by image_dataset_from_directory.
    return json.loads(Path(path).read_text())


def preprocess(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)  # RGB
    x = tf.keras.utils.img_to_array(img)                             # float32, 0..255
    return preprocess_input(x[None, ...])                            # -> [-1, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=str(ROOT / "models" / "dbla_rice_model.keras"))
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model)
    probs = model.predict(preprocess(args.image), verbose=0)[0]
    names = load_class_names()
    for i in np.argsort(probs)[::-1]:
        print(f"{names[i]:<12s} {probs[i]:.4f}")


if __name__ == "__main__":
    main()
