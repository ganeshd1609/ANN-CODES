# ANN Practical 3 - Perceptron Even Odd ASCII

import numpy as np

class Perceptron:
    def __init__(self, input_size):
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand()

    def activate(self, inputs):
        weighted_sum = np.dot(inputs, self.weights) + self.bias
        return 1 if weighted_sum >= 0 else 0

    def train(self, training_data, epochs, learning_rate):
        for _ in range(epochs):
            for inputs, target in training_data:
                prediction = self.activate(inputs)
                error = target - prediction
                self.weights += learning_rate * error * np.array(inputs)
                self.bias += learning_rate * error

def ascii_to_binary(ascii_value):
    binary_representation = format(ascii_value, "08b")
    return [int(bit) for bit in binary_representation]

# 1 = even, 0 = odd
training_data = [
    (ascii_to_binary(ord("0")), 1),
    (ascii_to_binary(ord("1")), 0),
    (ascii_to_binary(ord("2")), 1),
    (ascii_to_binary(ord("3")), 0),
    (ascii_to_binary(ord("4")), 1),
    (ascii_to_binary(ord("5")), 0),
    (ascii_to_binary(ord("6")), 1),
    (ascii_to_binary(ord("7")), 0),
    (ascii_to_binary(ord("8")), 1),
    (ascii_to_binary(ord("9")), 0),
]

perceptron = Perceptron(input_size=8)
perceptron.train(training_data, epochs=1000, learning_rate=0.1)

test_inputs = [
    ascii_to_binary(ord("2")),
    ascii_to_binary(ord("5")),
    ascii_to_binary(ord("6")),
    ascii_to_binary(ord("9")),
]

for test_input in test_inputs:
    prediction = perceptron.activate(test_input)
    print(f"Predicted output for {test_input}: {'Even' if prediction else 'Odd'}")
