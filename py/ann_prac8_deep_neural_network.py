# ANN Practical 8 - Deep Neural Network

import numpy as np

class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.weights = []
        self.biases = []

        # Input to first hidden layer
        self.weights.append(np.random.randn(input_size, hidden_size))
        self.biases.append(np.zeros((1, hidden_size)))

        # Hidden layers
        for _ in range(hidden_layers - 1):
            self.weights.append(np.random.randn(hidden_size, hidden_size))
            self.biases.append(np.zeros((1, hidden_size)))

        # Output layer
        self.weights.append(np.random.randn(hidden_size, output_size))
        self.biases.append(np.zeros((1, output_size)))

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward_pass(self, X):
        self.z_values = []
        self.activation_values = [X]
        activation = X

        for i in range(self.hidden_layers):
            z = np.dot(activation, self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            activation = self.relu(z)
            self.activation_values.append(activation)

        z = np.dot(activation, self.weights[-1]) + self.biases[-1]
        self.z_values.append(z)
        output = self.softmax(z)
        self.activation_values.append(output)
        return output

    def backward_pass(self, X, y, learning_rate=0.01):
        m = X.shape[0]
        error = self.activation_values[-1] - y
        delta_output = error / m

        for i in range(self.hidden_layers, 0, -1):
            activation = self.activation_values[i]
            delta = np.dot(delta_output, self.weights[i].T)
            delta[activation <= 0] = 0

            self.weights[i] -= learning_rate * np.dot(self.activation_values[i].T, delta_output)
            self.biases[i] -= learning_rate * np.sum(delta_output, axis=0, keepdims=True)
            delta_output = delta

        self.weights[0] -= learning_rate * np.dot(X.T, delta_output)
        self.biases[0] -= learning_rate * np.sum(delta_output, axis=0, keepdims=True)

    def train(self, X, y, epochs=100, learning_rate=0.01):
        for epoch in range(epochs):
            output = self.forward_pass(X)
            self.backward_pass(X, y, learning_rate)

            if epoch % 10 == 0:
                loss = -np.mean(np.sum(y * np.log(output + 1e-8), axis=1))
                print(f"Epoch {epoch}, Loss: {loss}")

    def predict(self, X):
        return np.argmax(self.forward_pass(X), axis=1)

# Sample data
np.random.seed(0)
X = np.random.randn(1000, 10)
y = np.random.randint(0, 3, (1000, 1))

# One-hot encoding
y_one_hot = np.zeros((y.size, y.max() + 1))
y_one_hot[np.arange(y.size), y.flatten()] = 1

model = NeuralNetwork(
    input_size=X.shape[1],
    hidden_layers=1,
    hidden_size=100,
    output_size=y_one_hot.shape[1]
)

model.train(X, y_one_hot, epochs=100, learning_rate=0.1)
predictions = model.predict(X)
print("Predictions:", predictions[:30])
