# function to train the model takes training data and hyperparameters
from ANN.network import forward_propogation,back_propogation,predict
from ANN.optimizer import sgd
import numpy as np

def initialize_parameters(layer_sizes):
    weights = []
    biases = []

    for i in range(1, len(layer_sizes)):
        weights.append(np.random.randn(layer_sizes[i], layer_sizes[i - 1]) * 0.01)
        biases.append(np.zeros((layer_sizes[i], 1)))

    return weights, biases

def train_model(X,y,hyperparams):
    weights, biases = initialize_parameters(hyperparams["layer_sizes"])
    learning_rate = hyperparams.get("learning_rate", 0.01)
    num_layers = hyperparams["num_layers"]
    verbose = hyperparams.get("verbose", False)
    print_every = hyperparams.get("print_every", 1)

    for epoch in range(0,hyperparams["epochs"]):
        z_history = []
        a_history = []

        # forward
        a_prev = X
        for i in range(0, num_layers):
            z,a = forward_propogation(a_prev,weights,biases,i,num_layers)
            z_history.append(z)
            a_history.append(a)
            a_prev = a

        # loss
        y_pred = a
        m = X.shape[1]
        loss = (1 / (2 * m)) * np.sum((y - y_pred) ** 2)

        #backpropagation
        delta_history = [None] * num_layers
        dW_history = [None] * num_layers
        db_history = [None] * num_layers

        last_layer = num_layers - 1
        delta_history[last_layer] = (y_pred - y) / m
        a_prev = X if last_layer == 0 else a_history[last_layer - 1]
        dW_history[last_layer] = np.dot(delta_history[last_layer], a_prev.T)
        db_history[last_layer] = np.sum(delta_history[last_layer], axis=1, keepdims=True)

        for i in reversed(range(0,last_layer)):
            a_prev = X if i == 0 else a_history[i - 1]
            weights_next = weights[i + 1]
            delta_next = delta_history[i + 1]
            z_curr = z_history[i]
            delta_curr, dW, db = back_propogation(delta_next,weights_next,z_curr,a_prev)
            delta_history[i] = delta_curr
            dW_history[i] = dW
            db_history[i] = db
        
        #update weights
        weights, biases = sgd(weights,biases,dW_history,db_history,learning_rate)

        if verbose and ((epoch + 1) % print_every == 0 or epoch == 0):
            print(f"Epoch {epoch + 1} loss {loss}")

    model = {
        "weights": weights,
        "biases": biases,
        "loss": loss,
        "hyperparams": hyperparams,
    }

    return model


def evaluate_model(X, y, model):
    y_pred = predict(X, model["weights"], model["biases"])
    m = X.shape[1]
    loss = (1 / (2 * m)) * np.sum((y - y_pred) ** 2)

    return loss
