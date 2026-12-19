import numpy as np
from numpy.char import index


class Layer:
    def __init__(self, size, prev_size, layer="sigmoid"):
        if layer == "sigmoid":
            self.W = np.random.normal(
                0,
                np.sqrt(1 / prev_size),
                size=(size, prev_size)
            )
            self.B = np.zeros((size, 1))
            print("Sigmoid")
            self.activation = Sigmoid()
        elif layer == "relu":
            self.W = np.random.normal(
                0,
                np.sqrt(2 / prev_size),
                size=(size, prev_size)
            )
            self.B = np.zeros((size, 1))
            print("ReLU")
            self.activation = ReLU()
        elif layer == "softmax":
            self.W = np.random.normal(
                0,
                np.sqrt(1 / prev_size),
                size=(size, prev_size)
            )
            self.B = np.zeros((size, 1))
            print("Softmax")
            self.activation = Softmax()

    def forward_pass(self, x):
        self.inputs = x
        z = self.inputs @ self.W.T + self.B.T
        return self.activation.forward_pass(z)

    def backward_pass(self, dW):
        dZ = self.activation.backward_pass(dW)
        dW = dZ.T @ self.inputs
        dB = np.sum(dZ, axis=0, keepdims=True).T
        input_grad = dZ @ self.W
        self.W -= lr * dW
        self.B -= lr * dB
        return input_grad


class Sigmoid():
    def forward_pass(self, x):
        self.output = 1 / (1 + np.exp(-x))
        return self.output

    def backward_pass(self, dW):
        return dW * self.output * (1 - self.output)

class ReLU(): # Using a leaky ReLU to combat dead nodes
    def forward_pass(self, x):
        self.input = x
        return np.where(self.input > 0, self.input, self.input * 0.01)

    def backward_pass(self, dW):
        return dW * np.where(self.input > 0, 1, 0.01)

class Softmax():
    def forward_pass(self, x):
        shifted = x - np.max(x, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        self.output = exponentials / np.sum(
            exponentials, axis=1, keepdims=True
        )
        return self.output

    def backward_pass(self, output_gradient):
        dot_product = np.sum(
            output_gradient * self.output,
            axis = 1,
            keepdims=True
        )
        return self.output * (output_gradient - dot_product)


def catagorical_cross_entropy(predictions, targets):
    epsilon = 1e-12
    predictions = np.clip(predictions, epsilon, 1 - epsilon)
    return -np.mean(np.sum(targets * np.log(predictions), axis= 1))

X_OR_INPUT = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
X_OR_OUTPUT = np.array([[0, 1], [1, 0], [1, 0], [0, 1]])

lr = 0.1


def test_network():
    layer_sizes = [2, 4, 8, 2, 2]
    layers = []

    for i in range(1, len(layer_sizes)):
        if i == len(layer_sizes) - 1:
            layers.append(Layer(layer_sizes[i], layer_sizes[i-1], "softmax"))
            continue
        layers.append(Layer(layer_sizes[i], layer_sizes[i - 1], "relu"))

    epoch = 10000

    for _ in range(epoch):
        acitivations = X_OR_INPUT
        for layer in layers: # Forward Pass
            acitivations = layer.forward_pass(acitivations)
        predictions = acitivations # Model predicitons

        gradient = (predictions - X_OR_OUTPUT) / X_OR_OUTPUT.shape[0]

        for index in reversed(range(len(layers))):
            layer = layers[index]

            if index == len(layers) - 1:
                dZ = gradient
                dW = dZ.T @ layer.inputs
                dB = np.sum(dZ, axis=0, keepdims=True).T
                gradient = dZ @ layer.W
                layer.W -= lr * dW
                layer.B -= lr * dB
            else:
                gradient = layer.backward_pass(gradient)

        if _ % 1000 == 0:
            print(_, catagorical_cross_entropy(predictions, X_OR_OUTPUT))

    pred = X_OR_INPUT
    for layer in layers:
        pred = layer.forward_pass(pred)

    loss = catagorical_cross_entropy(pred, X_OR_OUTPUT)
    return pred, loss



