# ANN Practical 2 - McCulloch Pitts ANDNOT

class McCullochPittsNeuron:
    def __init__(self, weights, threshold):
        self.weights = weights
        self.threshold = threshold

    def activate(self, inputs):
        weighted_sum = sum(w * x for w, x in zip(self.weights, inputs))
        return 1 if weighted_sum >= self.threshold else 0

# ANDNOT function: x1 AND NOT x2
def ANDNOT(x1, x2):
    neuron = McCullochPittsNeuron(weights=[1, -1], threshold=1)
    return neuron.activate([x1, x2])

print("ANDNOT(0, 0) =", ANDNOT(0, 0))
print("ANDNOT(0, 1) =", ANDNOT(0, 1))
print("ANDNOT(1, 0) =", ANDNOT(1, 0))
print("ANDNOT(1, 1) =", ANDNOT(1, 1))
