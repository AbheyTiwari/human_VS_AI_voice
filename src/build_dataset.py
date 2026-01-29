import os
import numpy as np
from audio_utils import load_audio
from features import extract_features
def build_dataset(base_path="data"):
    X = []
    y = []

    classes = {
        "human": 0,
        "ai": 1
    }

    for cls, label in classes.items():
        cls_path = os.path.join(base_path, cls)

        for file in os.listdir(cls_path):
            if not file.lower().endswith(".wav"):
                continue

            path = os.path.join(cls_path, file)

            try:
                audio = load_audio(path)
                features = extract_features(audio)
                X.append(features)
                y.append(label)
            except Exception as e:
                print(f"Skipping {path}: {e}")

    return np.array(X), np.array(y)
