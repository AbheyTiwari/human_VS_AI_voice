import librosa
import numpy as np

def extract_features(y, sr=16000):
    features = []

    # MFCCs (timbre)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    features.extend(mfcc.mean(axis=1))
    features.extend(mfcc.std(axis=1))

    # Spectral centroid (brightness)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append(spectral_centroid.mean())
    features.append(spectral_centroid.std())

    # Spectral rolloff (energy distribution)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features.append(spectral_rolloff.mean())
    features.append(spectral_rolloff.std())

    # Zero Crossing Rate (signal smoothness)
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append(zcr.mean())
    features.append(zcr.std())

    return np.array(features)
