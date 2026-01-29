import numpy as np
from build_dataset import build_dataset

X, y = build_dataset()

np.save("X.npy", X)
np.save("y.npy", y)

print("Saved:")
print("X shape:", X.shape)
print("y shape:", y.shape)
