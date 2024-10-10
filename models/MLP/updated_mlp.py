
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

class MLP:
    def __init__(self, lr = 0.01, activation = 'sigmoid', optimizer = 'sgd', hidden_layers = 2, neurons_per_layer = [10, 10], batch_size = 32, epochs = 100):
        self.lr = lr
        self.activation = activation
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
    
    def init_weights(self, X, y, hidden_layers = 2, neurons_per_layer = [10,10]):
        """
        Shape of X = [N, D]
        N: Number of samples
        D: Number of features

         Shape of model: [W1, W2, W3, ..., W_{hidden_layers}], 
            W1: [D, neurons_per_layer]
            W2: [neurons_per_layer, neurons_per_layer]
            ...
            W_{hidden_layers}: [neurons_per_layer, 1]

        Shape of y = [N, 1]

        """

        if len(neurons_per_layer) != hidden_layers:
            raise ValueError('Number of neurons per layer should be equal to number of hidden layers')

        self.model = []
        for i in range(hidden_layers):
            if i == 0:
                self.model.append(np.random.randn(X.shape[1], neurons_per_layer[i]) / np.sqrt(X.shape[1]))
            elif i == hidden_layers - 1:
                self.model.append(np.random.randn(neurons_per_layer[i], y.shape[1]) / np.sqrt(neurons_per_layer[i]))
            else:
                self.model.append(np.random.randn(neurons_per_layer[i-1], neurons_per_layer[i]) / np.sqrt(neurons_per_layer[i-1]))

    def set_lr(self, lr):
        self.lr = lr

    def set_activation(self, activation):
        self.activation = activation

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def set_hidden_layers(self, hidden_layers):
        self.hidden_layers = hidden_layers
        self.__init__(self.lr, self.activation, self.optimizer, self.hidden_layers, self.neurons_per_layer, self.batch_size, self.epochs)

    def set_neurons_per_layer(self, neurons_per_layer):
        self.neurons_per_layer = neurons_per_layer
        self.__init__(self.lr, self.activation, self.optimizer, self.hidden_layers, self.neurons_per_layer, self.batch_size, self.epochs)
    
    def set_batch_size(self, batch_size):
        self.batch_size = batch_size

    def set_epoches(self, epochs):
        self.epochs = epochs

    def forward(self, X):
        self.outputs = []
        self.raw_outputs = []
        
        for i in range(self.hidden_layers):
            if i == 0:
                self.raw_outputs.append(X @ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
            elif i == self.hidden_layers - 1:
                self.raw_outputs.append(self.outputs[-1] @ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
            else:
                self.raw_outputs.append(self.outputs[-1] @ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))

            # Debug: Check for NaN after each forward step
            if np.isnan(self.outputs[-1]).any():
                print(f"NaN detected in forward pass at layer {i}")
        return self.outputs[-1]

    def backward(self, X, y):
        self.delta = []
        dJdW = []
        
        for i in range(self.hidden_layers - 1, -1, -1):
            if i == self.hidden_layers - 1:
                self.delta.append((self.outputs[-1] - y) * self.activation_derivative(self.raw_outputs[-1]))
            else:
                self.delta.append(self.delta[-1] @ self.model[i + 1].T * self.activation_derivative(self.raw_outputs[i]))

            # Debug: Check for NaN in delta
            if np.isnan(self.delta[-1]).any():
                print(f"NaN detected in backward pass at layer {i}")

        self.delta = self.delta[::-1]
    
        for i in range(self.hidden_layers):
            if i == 0:
                dJdW.append(X.T @ self.delta[i])
            else:
                dJdW.append(self.outputs[i - 1].T @ self.delta[i])

            # Debug: Check for NaN in gradients
            if np.isnan(dJdW[-1]).any():
                print(f"NaN detected in gradients at layer {i}")

        # Gradient clipping to prevent NaN values
        dJdW = [np.clip(dw, -1, 1) for dw in dJdW]
        return dJdW

    def activation_fn(self, x):
        x = np.clip(x, -100, 100)  # Clamping to prevent overflow
        if self.activation == 'sigmoid':
            return np.longdouble(1 / (1 + np.exp(-x)))
        elif self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'tanh':
            return np.longdouble(np.tanh(x))
        else:
            return x
    
    def activation_derivative(self, z):
        if self.activation == 'sigmoid':
            return np.longdouble(np.exp(-z) / (1 + np.exp(-z)) ** 2)
        elif self.activation == 'relu':
            return 1 * (z > 0)
        elif self.activation == 'tanh':
            return np.longdouble(1 - z ** 2)
        else:
            return z

    def cost_fn(self, X, y):
        return np.longdouble(np.sum(self.forward(X) - y) ** 2)
        

    def predict(self, X):
        return self.forward(X)
    
    def fit(self, X, y):
        self.init_weights(X, y, self.hidden_layers, self.neurons_per_layer)
        if self.optimizer == 'mini-batch':
            for epoch in range(self.epochs):
                for i in range(0, X.shape[0], self.batch_size):
                    X_batch = X[i:i+self.batch_size]
                    y_batch = y[i:i+self.batch_size]

                    self.forward(X_batch)
                    dJdW = self.backward(X_batch, y_batch)
                    for i in range(self.hidden_layers):
                        self.model[i] -= self.lr * dJdW[i]

                    print(f'Epoch: {epoch} Loss: {self.cost_fn(X_batch, y_batch)}')

        elif self.optimizer == 'batch':
            for epoch in range(self.epochs):
                self.forward(X)
                dJdW = self.backward(X, y)
                for i in range(self.hidden_layers):
                    self.model[i] -= self.lr * dJdW[i]
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)}')

        elif self.optimizer == 'sgd':
            for epoch in range(self.epochs):
                for i in range(X.shape[0]):
                    X_single = X[i: i+1]
                    y_single = y[i: i+1]

                    self.forward(X_single)
                    dJdW = self.backward(X_single, y_single)
                    for i in range(self.hidden_layers):
                        self.model[i] -= self.lr * dJdW[i]
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)}')

import pandas as pd

def NormalizeAndStandardize(data):
    data = data.drop(columns=['Id'])
    labels = data.columns
    data = data.to_numpy()
    for i in range(data.shape[1]):
        # data[:, i] = (data[:, i] - np.mean(data[:, i]))/np.std(data[:, i])
        data[:, i] = (data[:, i] - np.min(data[:, i]))/(np.max(data[:, i]) - np.min(data[:, i]))
    return pd.DataFrame(data, columns=labels)

## testin the model
data = pd.read_csv(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\WineQT.csv')
data = data.drop(columns=['Id'])
# print(data.info())

# normalized_data = NormalizeAndStandardize(data)
# normalized_data['quality'] = data['quality']
# data = normalized_data

labels = data.columns
print(labels)
y = data['quality']
y = pd.get_dummies(y)
# print(y)
X = data.drop(columns=['quality'])

X = X.to_numpy()
# y = y.to_numpy().reshape(-1, 1)
y = y.to_numpy()

mlp = MLP(lr = 0.01, activation = 'tanh', optimizer = 'mini-batch', hidden_layers = 2, neurons_per_layer = [10, 10], batch_size = 32, epochs = 100)
mlp.fit(X, y)

print('Predicting the values')

print(mlp.forward(X[30]))
print(y[30])