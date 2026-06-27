def sgd(weights, biases, dW_history, db_history, learning_rate):
    for i in range(0, len(weights)):
        weights[i] = weights[i] - learning_rate * dW_history[i]
        biases[i] = biases[i] - learning_rate * db_history[i]

    return weights, biases
