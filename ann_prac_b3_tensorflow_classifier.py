# ANN Practical B3 - TensorFlow Classifier

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Define sizes
input_size = 3
output_size = 3

# Define neural network
model = keras.Sequential([
    layers.Input(shape=(input_size,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(output_size, activation="softmax")
])

# Compile
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Data
input_data = [[0.1, 0.2, 0.3]]
output_data = [[0, 1, 0]]

# Convert to tensor
input_data = tf.convert_to_tensor(input_data, dtype=tf.float32)
output_data = tf.convert_to_tensor(output_data, dtype=tf.float32)

# Train
model.fit(input_data, output_data, epochs=10, batch_size=1)

# Predict
predictions = model.predict(input_data)
print("Predictions:", predictions)
