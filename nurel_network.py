import random
import numpy as np

XOR_GATE_INPUTS = np.array([
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1)
])

XOR_GATE_OUTPUTS = np.array([
    0,
    1,
    1,
    0
])

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def single_layer_nurel_network():
    w1 = random.uniform(-1, 1)
    w2 = random.uniform(-1, 1)
    b = random.uniform(-1, 1)
    epochs = 5000
    lr = 1.0

    for epoch in range(epochs):
        # Training logic goes here
        loss = 0
        # For every epoch, need to run all inputs through the network
        for (i1, i2), output in zip(XOR_GATE_INPUTS, XOR_GATE_OUTPUTS):
            output_pred = sigmoid((i1*w1) + (i2*w2) + b) # Y5 on notecard
            output_error = output - output_pred
            loss += output_error ** 2
            delta = output_pred * (1-output_pred) * output_error
            w1 += lr * delta * i1
            w2 += lr * delta * i2
            b += lr * delta

        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss/4}")
            
    # The following formula is how you predict
    # w1 * i1 + w2 * i2 + b = s1
    # sigmoid(s1) = 1/(1 + np.exp(-s1))
    # From there see find the loss: output - actual ouput = error.
    # Find output error, then hidden error, then use to find weight error and update
    # Output error = o5 = x(1-x)(error)
    # Hidden error = o3 = z(1-z)(w1 dot product o5)
    # Weight error = change in w1 = lr * o3 * y1

    return w1, w2, b


# def create_network(layer_sizes):
#     weights = []
#     biases = []
#     for i in range(len(layer_sizes) - 1):
#         weight_matrix = np.random.uniform(-1, 1, (layer_sizes[i], layer_sizes[i + 1]))
#         bias_vector = np.random.uniform(-1, 1, (layer_sizes[i + 1]))
#         weights.append(weight_matrix)
#         biases.append(bias_vector)
#     return weights, biases

# def forward_pass(inputs, weights, biases):
#     activations = [inputs]

#     A = inputs

#     for W, b in zip(weights, biases):
#         A = sigmoid(A @ W + b)
#         activations.append(A)

#     return activations

# def backward_pass(weights, activations, input_answer):
#     grad_weight = []
#     grad_biases = []

#     m = len(input_answer)

#     # activations[-1] gets the last element in array. [-2] would get the second to last
#     # Below is the error
#     dA = activations[-1] - input_answer

#     for layer in reversed(range(len(weights))):
#         # Note: it is in reverse, backward_pass starts from end to update all weights
#         A_current = activations[layer + 1]
#         A_previous = activations[layer]

#         # Update weights and add them to arrays
#         # Hidden error
#         dZ = dA * sigmoid_derivative(A_current)

#         # A_previous.T: .T is transpose, rows become columns and columns become rows
#         dW = (A_previous.T @ dZ)/m

#         # axis = 0 means to sum down the rows(first dimension), keepdims perserves the shape
#         # axis = 1 would run across the second dimension
#         db = (np.sum(
#             dZ,
#             axis=0
#         )/m)

#         grad_weight.insert(0, dW)
#         grad_biases.insert(0, db)

#         if layer > 0:
#             dA = dZ @ weights[layer].T

#     return grad_weight, grad_biases

# def update_parameters(weights, biases, grad_weight, grad_biases, learning_rate):

#     for i in range(len(weights)):
#         weights[i] -= (
#             learning_rate * grad_weight[i]
#         )

#         biases[i] -= (
#             learning_rate * grad_biases[i]
#         )

class Sigmoid:
    def forward_pass(self, z):
        self.out = sigmoid(z)
        return self.out

    def backward_pass(self, dA):
        return dA * sigmoid_derivative(self.out)

class ReLu:
    def forward_pass(self, z):
        self.mask = z > 0 # Compares all array values to 0
        return z * self.mask
        
    def backward_pass(self, d):
        return d * self.mask

class Linear:
    def __init__(self, n_in, n_out, activation):
        # ReLu init
        if activation == "relu":
            self.W = np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)
            self.B = np.full((1, n_out), 0.1)
        
        # Sigmoid init
        if activation == "sigmoid":
            self.W = np.random.uniform(-1, 1, (n_in, n_out))
            self.B = np.random.uniform(-1, 1, (n_out))

    def forward_pass(self, x):
        self.x = x
        return x @ self.W + self.B

    def backward_pass(self, dZ):
        self.dW = self.x.T @ dZ
        self.db = dZ.sum(axis = 0)
        return dZ @ self.W.T

def test_multilayer_network():
    # Setup network
    architecture = [
        2,
        8,
        8,
        1
    ]

    layers = []

    # Create architecture
    for i in range(len(architecture) - 1):
        # layers += [Linear(architecture[i], architecture[i+1]), Sigmoid()]
        if i == (len(architecture) - 2):
            print("Output layer is Sigmoid")
            layers += [Linear(architecture[i], architecture[i+1], "sigmoid"), Sigmoid()]
        else:
            print("Hidden layers are ReLU")
            layers += [Linear(architecture[i], architecture[i+1], "relu"), ReLu()]

    # Train model network

    epochs = 30000
    learning_rate = 0.1

    y = XOR_GATE_OUTPUTS.reshape(-1,1)
    for epoch in range(epochs):
        # Init to use later
        x = XOR_GATE_INPUTS
        d = 1
        for layer in layers:
            x = layer.forward_pass(x)
        
        d = (x - y)/len(y)

        for layer in reversed(layers):
            d = layer.backward_pass(d)

        for layer in layers:
            if isinstance(layer,Linear):
                layer.W -= learning_rate * layer.dW
                layer.B -= learning_rate * layer.db

    # Test
    x = XOR_GATE_INPUTS
    for layer in layers: x = layer.forward_pass(x)

    for inp, pred, target in zip(XOR_GATE_INPUTS, x, y):
        print(inp, f"pred={pred[0]:.3f}", "target=", target[0])
    print("Final loss:", np.mean((x - y) ** 2))
    print("All correct:", np.array_equal(np.round(x), y))



    # for epoch in range(epochs):
    #     activations = forward_pass(
    #         XOR_GATE_INPUTS,
    #         weights,
    #         biases
    #     )

    #     predictions = activations[-1]

    #     loss = np.mean(
    #         (predictions - XOR_GATE_OUTPUTS.reshape(-1,1)) ** 2
    #     )

    #     grad_W, grad_B = backward_pass(
    #         weights,
    #         activations,
    #         XOR_GATE_OUTPUTS.reshape(-1, 1)
    #     )

    #     update_parameters(weights, biases, grad_W, grad_B, learning_rate)

    #     if epoch % 1000 == 0:
    #         print(
    #             f"Epoch {epoch}"
    #             f" | Loss = {loss:.6f}"
    #         )

    # Test
    # activations = forward_pass(XOR_GATE_INPUTS, weights, biases)

    # print("Final prediction:")
    # print(activations[-1])
    return "Did it!"


    





# def multi_layer_nurel_network(num_layers):
#     if num_layers == 0:
#         return single_layer_nurel_network()
#     if num_layers < 1:
#         raise ValueError("num_layers must be non-negative")

#     neurons_per_layer = 4
#     input_weights = [
#         [random.uniform(-1, 1) for _ in range(neurons_per_layer)]
#         for _ in range(2)
#     ]
#     hidden_weights = [
#         [
#             [random.uniform(-1, 1) for _ in range(neurons_per_layer)]
#             for _ in range(neurons_per_layer)
#         ]
#         for _ in range(num_layers - 1)
#     ]
#     output_weights = [random.uniform(-1, 1) for _ in range(neurons_per_layer)]
#     hidden_biases = [
#         [random.uniform(-1, 1) for _ in range(neurons_per_layer)]
#         for _ in range(num_layers)
#     ]
#     output_bias = random.uniform(-1, 1)
#     epochs = 10000
#     lr = 0.5

#     for epoch in range(epochs):
#         loss = 0

#         for (i1, i2), output in zip(XOR_GATE_INPUTS, XOR_GATE_OUTPUTS):
#             inputs = [i1, i2]
#             hidden_activations = []

#             first_layer = [
#                 sigmoid(
#                     sum(inputs[k] * input_weights[k][j] for k in range(2))
#                     + hidden_biases[0][j]
#                 )
#                 for j in range(neurons_per_layer)
#             ]
#             hidden_activations.append(first_layer)

#             for layer in range(1, num_layers):
#                 previous_activations = hidden_activations[layer - 1]
#                 current_activations = [
#                     sigmoid(
#                         sum(
#                             previous_activations[k] * hidden_weights[layer - 1][k][j]
#                             for k in range(neurons_per_layer)
#                         )
#                         + hidden_biases[layer][j]
#                     )
#                     for j in range(neurons_per_layer)
#                 ]
#                 hidden_activations.append(current_activations)

#             output_prediction = sigmoid(
#                 sum(
#                     hidden_activations[-1][j] * output_weights[j]
#                     for j in range(neurons_per_layer)
#                 )
#                 + output_bias
#             )
#             print(f"Prediction: {output_prediction}")
#             loss += (output - output_prediction) ** 2

#             output_delta = (
#                 output_prediction
#                 * (1 - output_prediction)
#                 * (output - output_prediction)
#             )
#             hidden_deltas = [[0.0] * neurons_per_layer for _ in range(num_layers)]
#             for layer in range(num_layers - 1, -1, -1):
#                 for neuron in range(neurons_per_layer):
#                     activation = hidden_activations[layer][neuron]
#                     if layer == num_layers - 1:
#                         downstream_error = output_weights[neuron] * output_delta
#                     else:
#                         downstream_error = sum(
#                             hidden_weights[layer][neuron][next_neuron]
#                             * hidden_deltas[layer + 1][next_neuron]
#                             for next_neuron in range(neurons_per_layer)
#                         )
#                     hidden_deltas[layer][neuron] = (
#                         activation * (1 - activation) * downstream_error
#                     )

#             for neuron in range(neurons_per_layer):
#                 output_weights[neuron] += (
#                     lr * output_delta * hidden_activations[-1][neuron]
#                 )
#             output_bias += lr * output_delta

#             for layer in range(num_layers - 1, 0, -1):
#                 previous_activations = hidden_activations[layer - 1]
#                 for source_neuron in range(neurons_per_layer):
#                     for destination_neuron in range(neurons_per_layer):
#                         hidden_weights[layer - 1][source_neuron][destination_neuron] += (
#                             lr
#                             * hidden_deltas[layer][destination_neuron]
#                             * previous_activations[source_neuron]
#                         )
#                 for neuron in range(neurons_per_layer):
#                     hidden_biases[layer][neuron] += lr * hidden_deltas[layer][neuron]

#             for neuron in range(neurons_per_layer):
#                 input_weights[0][neuron] += lr * hidden_deltas[0][neuron] * i1
#                 input_weights[1][neuron] += lr * hidden_deltas[0][neuron] * i2
#                 hidden_biases[0][neuron] += lr * hidden_deltas[0][neuron]

#         print(f"Epoch {epoch+1}/{epochs}, Loss: {loss/4}")

#     return input_weights, hidden_weights, output_weights, hidden_biases, output_bias
