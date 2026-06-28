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
#dl/dw = dl/da * da/dz * dz/dw
# a is activation function f(z) so da/dz is ummmmmm relu 0 or 1
# and dl/ da is loss wrt a soo delta_next * weights_next
# dz/ dw isss x since z = wx + b and dz/db is 1
def back_propogation(delta_next, weights_next, z_curr, a_prev):
    da_dz = (z_curr > 0).astype('float32')
    dl_da = np.dot(weights_next.T,delta_next)
    delta_curr = dl_da * da_dz
    dw = np.dot(delta_curr, a_prev.T)
    db = np.sum(delta_curr, axis = 1, keepdims=True)
    return delta_curr,dw,db