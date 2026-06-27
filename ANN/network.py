import numpy as np

#forward propogation input weights and biases are taken as input
def forward_propogation(inputs, weights, biases, i, num_layers):
    z = np.dot(weights[i], inputs) + biases[i]
    
    # ReLU activation
    if i == num_layers - 1:
        a = z
    else:
        a = np.maximum(0, z)
    
    return z, a


def predict(X, weights, biases):
    num_layers = len(weights)
    a = X

    for i in range(0, num_layers):
        z, a = forward_propogation(a, weights, biases, i, num_layers)

    return a


# back propogation function
def back_propogation(delta_next, weights_next, z_curr, a_prev):
    relu_derivative = (z_curr > 0).astype(float) #da/dz
    delta_curr = np.dot(weights_next.T, delta_next) * relu_derivative #dl/da * da/dz
    dW = np.dot(delta_curr, a_prev.T) #dw
    db = np.sum(delta_curr, axis=1, keepdims=True) #db

    return delta_curr, dW, db
