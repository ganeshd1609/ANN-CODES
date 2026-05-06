# ANN C1 - Simple Neural Network

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Sample data for OR gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float32")
y = np.array([[0], [1], [1], [1]], dtype="float32")

# Build model
model = keras.Sequential([
    layers.Input(shape=(2,)),
    layers.Dense(4, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train model
model.fit(X, y, epochs=1000, verbose=0)

# Evaluate
loss, acc = model.evaluate(X, y, verbose=0)
predictions = model.predict(X, verbose=0)

print("Predictions:")
print(predictions.round())
print("Accuracy:", acc)
