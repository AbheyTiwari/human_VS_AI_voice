import numpy as np
import joblib

from audio_utils import load_audio
from features import extract_features

# Load trained artifacts
model = joblib.load("audio_classifier.pkl")
scaler = joblib.load("scaler.pkl")

def predict_audio(path):
    audio = load_audio(path)
    features = extract_features(audio).reshape(1, -1)
    features = scaler.transform(features)

    prob_ai = model.predict_proba(features)[0][1]
    label = "AI" if prob_ai >= 0.5 else "Human"

    return label, prob_ai


if __name__ == "__main__":
    path = input("Enter path to .wav file: ").strip()
    label, confidence = predict_audio(path)

    print(f"\nPrediction: {label}")
    print(f"AI confidence: {confidence:.2f}")
