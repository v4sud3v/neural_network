import numpy as np
from keras.models import Sequential
from keras.layers import Dense

# Define the model
model = Sequential()
model.add(Dense(units=64, activation='relu', input_dim=100))
model.add(Dense(units=10, activation='softmax'))

# Compile the model
model.compile(loss='categorical_crossentropy',
              optimizer='sgd',
              metrics=['accuracy'])

# Generate dummy data
import numpy as np
data = np.random.random((1000, 100))
labels = np.random.randint(10, size=(1000, 1))

# Convert labels to binary class matrices (one-hot encoding)
from keras.utils import to_categorical
one_hot_labels = to_categorical(labels, num_classes=10)

# Train the model
model.fit(data, one_hot_labels, epochs=10, batch_size=32)
