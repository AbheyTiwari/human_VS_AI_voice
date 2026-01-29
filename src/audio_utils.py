import librosa
import numpy as np

TARGET_SR = 16000
DURATION = 3
SAMPLES = TARGET_SR * DURATION

def load_audio(path):
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)

    if len(y) > SAMPLES:
        y = y[:SAMPLES]
    else:
        y = np.pad(y, (0, SAMPLES - len(y)))

    return y
