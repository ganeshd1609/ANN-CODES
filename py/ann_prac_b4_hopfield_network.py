# ANN Practical B4 - Hopfield Network

import numpy as np

# Define vectors to be stored
vectors = np.array([
    [1, 1, -1, -1],
    [-1, -1, 1, 1],
    [1, -1, 1, -1],
    [-1, 1, -1, 1]
])

# Calculate weight matrix
weights = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        if i == j:
            weights[i, j] = 0
        else:
            weights[i, j] = np.sum(vectors[i] * vectors[j])

def activation(x):
    return np.where(x >= 0, 1, -1)

def hopfield(input_vector, weights):
    output_vector = activation(np.dot(weights, input_vector))
    return output_vector

# Test
input_vector = vectors[0]
output_vector = hopfield(input_vector, weights)

print("Input vector:")
print(input_vector)
print("Output vector:")
print(output_vector)
