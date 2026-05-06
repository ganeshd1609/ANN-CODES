# ANN Practical B2 - ART1 Network

import numpy as np

class ART1:
    def __init__(self, input_size, rho=0.5):
        self.input_size = input_size
        self.rho = rho
        self.weights = []

    def choice_function(self, x, w):
        alpha = 0.001
        return np.sum(np.minimum(x, w)) / (alpha + np.sum(w))

    def match_function(self, x, w):
        return np.sum(np.minimum(x, w)) / np.sum(x)

    def train(self, X):
        for x in X:
            if len(self.weights) == 0:
                self.weights.append(x.copy())
                continue

            matched = False
            T = [self.choice_function(x, w) for w in self.weights]
            sorted_indices = np.argsort(T)[::-1]

            for j in sorted_indices:
                w = self.weights[j]
                if self.match_function(x, w) >= self.rho:
                    self.weights[j] = np.minimum(x, w)
                    matched = True
                    break

            if not matched:
                self.weights.append(x.copy())

    def predict(self, X):
        results = []
        for x in X:
            T = [self.choice_function(x, w) for w in self.weights]
            results.append(np.argmax(T))
        return results

X = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 0]
])

art1 = ART1(input_size=3, rho=0.6)
art1.train(X)
predictions = art1.predict(X)

print("Cluster assignments:", predictions)
print("Learned weights:")
for w in art1.weights:
    print(w)
