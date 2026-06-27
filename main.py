import pandas as pd
from ANN.train import train_model, evaluate_model

#load data
data = pd.read_csv("data.csv")
X = data[["feature_1", "feature_2", "feature_3"]].to_numpy().T
y = data[["target"]].to_numpy().T

#clean and pre process data

#initalize model
hyperparams = {
    "layer_sizes": [3, 4, 1],
    "num_layers": 2,
    "epochs": 100,
    "learning_rate": 0.01,
    "verbose": True,
    "print_every": 10,
}

#train model
model = train_model(X, y, hyperparams)

#evaluate model
loss = evaluate_model(X, y, model)
print("Training loss:", model["loss"])
print("Evaluation loss:", loss)
