from src.audio_utils import load_audio
from src.features import extract_features

y = load_audio("C:\\Users\\Abhey Dev\\Desktop\\Audio\\Recording.wav")
features = extract_features(y)

print(features.shape)
print(features)