
# import numpy as np
# import matplotlib.pyplot as plt
# import pandas as pd

# class MLP:
#     def __init__(self, lr = 0.01, activation = 'sigmoid', optimizer = 'sgd', hidden_layers = 2, neurons_per_layer = [10, 10], batch_size = 32, epochs = 100):
#         self.lr = lr
#         self.activation = activation
#         self.optimizer = optimizer
#         self.hidden_layers = hidden_layers
#         self.neurons_per_layer = neurons_per_layer
#         self.batch_size = batch_size
#         self.epochs = epochs
    
#     def init_weights(self, X, y, hidden_layers = 2, neurons_per_layer = [10,10]):
#         """
#         Shape of X = [N, D]
#         N: Number of samples
#         D: Number of features

#          Shape of model: [W1, W2, W3, ..., W_{hidden_layers}], 
#             W1: [D, neurons_per_layer]
#             W2: [neurons_per_layer, neurons_per_layer]
#             ...
#             W_{hidden_layers}: [neurons_per_layer, 1]

#         Shape of y = [N, 1]

#         """

#         if len(neurons_per_layer) != hidden_layers:
#             raise ValueError('Number of neurons per layer should be equal to number of hidden layers')

#         self.model = []
#         for i in range(hidden_layers):
#             if i == 0:
#                 self.model.append(np.random.randn(X.shape[1], neurons_per_layer[i]) / np.sqrt(X.shape[1]))
#             elif i == hidden_layers - 1:
#                 self.model.append(np.random.randn(neurons_per_layer[i], y.shape[1]) / np.sqrt(neurons_per_layer[i]))
#             else:
#                 self.model.append(np.random.randn(neurons_per_layer[i-1], neurons_per_layer[i]) / np.sqrt(neurons_per_layer[i-1]))

#     def set_lr(self, lr):
#         self.lr = lr

#     def set_activation(self, activation):
#         self.activation = activation

#     def set_optimizer(self, optimizer):
#         self.optimizer = optimizer

#     def set_hidden_layers(self, hidden_layers):
#         self.hidden_layers = hidden_layers
#         self.__init__(self.lr, self.activation, self.optimizer, self.hidden_layers, self.neurons_per_layer, self.batch_size, self.epochs)

#     def set_neurons_per_layer(self, neurons_per_layer):
#         self.neurons_per_layer = neurons_per_layer
#         self.__init__(self.lr, self.activation, self.optimizer, self.hidden_layers, self.neurons_per_layer, self.batch_size, self.epochs)
    
#     def set_batch_size(self, batch_size):
#         self.batch_size = batch_size

#     def set_epoches(self, epochs):
#         self.epochs = epochs

#     def forward(self, X):
#         self.outputs = []
#         self.raw_outputs = []
        
#         for i in range(self.hidden_layers):
#             if i == 0:
#                 self.raw_outputs.append(X @ self.model[i])
#                 self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
#             elif i == self.hidden_layers - 1:
#                 self.raw_outputs.append(self.outputs[-1] @ self.model[i])
#                 self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
#             else:
#                 self.raw_outputs.append(self.outputs[-1] @ self.model[i])
#                 self.outputs.append(self.activation_fn(self.raw_outputs[-1]))

#             # Debug: Check for NaN after each forward step
#             if np.isnan(self.outputs[-1]).any():
#                 print(f"NaN detected in forward pass at layer {i}")
#         return self.outputs[-1]

#     def backward(self, X, y):
#         self.delta = []
#         dJdW = []
        
#         for i in range(self.hidden_layers - 1, -1, -1):
#             if i == self.hidden_layers - 1:
#                 self.delta.append((self.outputs[-1] - y) * self.activation_derivative(self.raw_outputs[-1]))
#             else:
#                 self.delta.append(self.delta[-1] @ self.model[i + 1].T * self.activation_derivative(self.raw_outputs[i]))

#             # Debug: Check for NaN in delta
#             if np.isnan(self.delta[-1]).any():
#                 print(f"NaN detected in backward pass at layer {i}")

#         self.delta = self.delta[::-1]
    
#         for i in range(self.hidden_layers):
#             if i == 0:
#                 dJdW.append(X.T @ self.delta[i])
#             else:
#                 dJdW.append(self.outputs[i - 1].T @ self.delta[i])

#             # Debug: Check for NaN in gradients
#             if np.isnan(dJdW[-1]).any():
#                 print(f"NaN detected in gradients at layer {i}")

#         # Gradient clipping to prevent NaN values
#         dJdW = [np.clip(dw, -1, 1) for dw in dJdW]
#         return dJdW

#     def activation_fn(self, x):
#         x = np.clip(x, -100, 100)  # Clamping to prevent overflow
#         if self.activation == 'sigmoid':
#             return np.longdouble(1 / (1 + np.exp(-x)))
#         elif self.activation == 'relu':
#             return np.maximum(0, x)
#         elif self.activation == 'tanh':
#             return np.longdouble(np.tanh(x))
#         else:
#             return x
    
#     def activation_derivative(self, z):
#         if self.activation == 'sigmoid':
#             return np.longdouble(np.exp(-z) / (1 + np.exp(-z)) ** 2)
#         elif self.activation == 'relu':
#             return 1 * (z > 0)
#         elif self.activation == 'tanh':
#             return np.longdouble(1 - z ** 2)
#         else:
#             return z

#     def cost_fn(self, X, y):
#         return np.longdouble(np.sum(self.forward(X) - y) ** 2)
        

#     def predict(self, X):
#         return self.forward(X)
    
#     def fit(self, X, y):
#         self.init_weights(X, y, self.hidden_layers, self.neurons_per_layer)
#         if self.optimizer == 'mini-batch':
#             for epoch in range(self.epochs):
#                 for i in range(0, X.shape[0], self.batch_size):
#                     X_batch = X[i:i+self.batch_size]
#                     y_batch = y[i:i+self.batch_size]

#                     self.forward(X_batch)
#                     dJdW = self.backward(X_batch, y_batch)
#                     for i in range(self.hidden_layers):
#                         self.model[i] -= self.lr * dJdW[i]

#                     print(f'Epoch: {epoch} Loss: {self.cost_fn(X_batch, y_batch)}')

#         elif self.optimizer == 'batch':
#             for epoch in range(self.epochs):
#                 self.forward(X)
#                 dJdW = self.backward(X, y)
#                 for i in range(self.hidden_layers):
#                     self.model[i] -= self.lr * dJdW[i]
#                 print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)}')

#         elif self.optimizer == 'sgd':
#             for epoch in range(self.epochs):
#                 for i in range(X.shape[0]):
#                     X_single = X[i: i+1]
#                     y_single = y[i: i+1]

#                     self.forward(X_single)
#                     dJdW = self.backward(X_single, y_single)
#                     for i in range(self.hidden_layers):
#                         self.model[i] -= self.lr * dJdW[i]
#                 print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)}')

# import pandas as pd

# def NormalizeAndStandardize(data):
#     data = data.drop(columns=['Id'])
#     labels = data.columns
#     data = data.to_numpy()
#     for i in range(data.shape[1]):
#         # data[:, i] = (data[:, i] - np.mean(data[:, i]))/np.std(data[:, i])
#         data[:, i] = (data[:, i] - np.min(data[:, i]))/(np.max(data[:, i]) - np.min(data[:, i]))
#     return pd.DataFrame(data, columns=labels)

# ## testin the model
# data = pd.read_csv(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\WineQT.csv')
# data = data.drop(columns=['Id'])
# # print(data.info())

# # normalized_data = NormalizeAndStandardize(data)
# # normalized_data['quality'] = data['quality']
# # data = normalized_data

# labels = data.columns
# print(labels)
# y = data['quality']
# y = pd.get_dummies(y)
# # print(y)
# X = data.drop(columns=['quality'])

# X = X.to_numpy()
# # y = y.to_numpy().reshape(-1, 1)
# y = y.to_numpy()

# mlp = MLP(lr = 0.01, activation = 'tanh', optimizer = 'mini-batch', hidden_layers = 2, neurons_per_layer = [10, 10], batch_size = 32, epochs = 100)
# mlp.fit(X, y)

# print('Predicting the values')

# print(mlp.forward(X[30]))
# print(y[30])







import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

class MLP:
    def __init__(self, lr = 0.01, activation = 'sigmoid', optimizer = 'sgd', hidden_layers = 2, neurons_per_layer = [10, 10], batch_size = 32, epochs = 100, classification = True):
        self.lr = lr
        self.activation = activation
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
        self.classification = classification
    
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
        for i in range(hidden_layers + 1):
            if i == 0:
                self.model.append((np.random.randn(X.shape[1], neurons_per_layer[i])/np.sqrt(X.shape[1])).astype(np.longdouble))
            elif i == hidden_layers :
                self.model.append((np.random.randn(neurons_per_layer[i-1], y.shape[1])/np.sqrt(neurons_per_layer[i-1])).astype(np.longdouble))
                
            else:
                self.model.append((np.random.randn(neurons_per_layer[i-1], neurons_per_layer[i])/np.sqrt(neurons_per_layer[i-1])).astype(np.longdouble))
            # print(f"Shape of model[{i}]: ", self.model[i].shape)
        # self.model = np.array(self.model)
    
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
        '''
        Shape of X: [N, D]
        Shape of model: [W1, W2, W3, ..., W_{hidden_layers}], 
            W1: [D, neurons_per_layer]
            W2: [neurons_per_layer, neurons_per_layer]
            ...
            W_{hidden_layers}: [neurons_per_layer, 1]

        Shape of outputs: [output1, output2, ..., output_{hidden_layers}]
            output1: [N, neurons_per_layer]
            output2: [N, neurons_per_layer]
            ...
            output_{hidden_layers}: [N, 1]
        
        Shape of raw_outputs: [raw_output1, raw_output2, ..., raw_output_{hidden_layers}]
            raw_output1: [N, neurons_per_layer]
            raw_output2: [N, neurons_per_layer]
            ...
            raw_output_{hidden_layers}: [N, 1]

        
        '''
        self.outputs = []
        self.raw_outputs = []
        
        for i in range(self.hidden_layers + 1):
            if i == 0:
                self.raw_outputs.append( X@ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
            elif i == self.hidden_layers:
                # print(self.outputs[-1].shape, self.model[i].shape)
                self.raw_outputs.append(self.outputs[-1] @ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
            else:
                self.raw_outputs.append( self.outputs[-1] @ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
        if self.classification:
            #soft max
            self.outputs[-1] = np.exp(self.outputs[-1])/np.sum(np.exp(self.outputs[-1]), axis = 1, keepdims=True)
        return self.outputs[-1]

    def backward(self, X, y):

        self.delta = []
        dJdW = []
        '''
            Shape of delta: [delta1, delta2, ..., delta_{hidden_layers}]
            delta1: [N, neurons_per_layer]
            delta2: [N, neurons_per_layer]
            ...
            delta_{hidden_layers}: [N, 1]

            Shape of dJdW: [dJdW1, dJdW2, ..., dJdW_{hidden_layers}]
            dJdW1: [D, neurons_per_layer]
            dJdW2: [neurons_per_layer, neurons_per_layer]
            ...
            dJdW_{hidden_layers}: [neurons_per_layer, 1]

            X: [N, D]
            y: [N, 1]

            raw_outputs: [raw_output1, raw_output2, ..., raw_output_{hidden_layers}]
            raw_output1: [N, neurons_per_layer]
            raw_output2: [N, neurons_per_layer]
            ...
            raw_output_{hidden_layers}: [N, 1]

            outputs: [output1, output2, ..., output_{hidden_layers}]
            output1: [N, neurons_per_layer]
            output2: [N, neurons_per_layer]
            ...
            output_{hidden_layers}: [N, 1]




             '''

        # Something is wrong here. 

        for i in range(self.hidden_layers , -1, -1):
            if i == self.hidden_layers :
                self.delta.append((self.outputs[-1] - y) * self.activation_derivative(self.raw_outputs[-1]))
            else:
                self.delta.append(self.delta[-1] @ self.model[i + 1].T * self.activation_derivative(self.raw_outputs[i]))

        # print("Len of delta",len(self.delta))
        self.delta = self.delta[::-1]
    
        for i in range(self.hidden_layers + 1):
            if i == 0:
                dJdW.append(X.T @ self.delta[i])
            else:
                dJdW.append(self.outputs[i - 1].T @ self.delta[i])
        return dJdW

    def activation_fn(self, x):
        if self.activation == 'sigmoid':
            return np.longdouble(1 / (1 + np.exp(-x)))

        elif self.activation == 'relu':
            return np.maximum(0, x)

        elif self.activation == 'tanh':
            return 1.7159 * np.tanh(2/3 * x)
        else:
            return x
    
    def activation_derivative(self, z):
        if self.activation == 'sigmoid':
            return np.longdouble(np.exp(-z) / (1 + np.exp(-z)) ** 2)

        elif self.activation == 'relu':
            return 1 * (z > 0)

        elif self.activation == 'tanh':
            return 1.14393 * (1 - np.tanh(2/3 * z) ** 2)

        else:
            return z

    def cost_fn(self, X, y):
        # Use mean squared error for regression, cross-entropy for classification
        y_pred = self.forward(X)
        if self.classification:
            epsilon = 1e-15
            y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
            return -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
        else:
            return np.mean((y_pred - y) ** 2)

    def predict(self, X):
        y_pred = self.forward(X)
        if self.classification:
            return np.argmax(y_pred, axis = 1)

        return self.forward(X)
    
    def fit(self, X, y):
        # do forward pass
        # do backward pass to get gradients
        # update weights

        self.init_weights(X, y, self.hidden_layers, self.neurons_per_layer)
        if self.optimizer == 'mini-batch':
            min = np.inf
            max = -np.inf
            for epoch in range(self.epochs):
                for i in range(0, X.shape[0], self.batch_size):
                    X_batch = X[i:i+self.batch_size]
                    y_batch = y[i:i+self.batch_size]

                    self.forward(X_batch)

                    self.dJdW = self.backward(X_batch, y_batch)
                    for i in range(self.hidden_layers):
                        # print(f"shape of model[{i}] and dJdW[{i}]: ", self.model[i].shape, dJdW[i].shape)
                        self.model[i] -= self.lr * self.dJdW[i]
                    # if self.cost_fn(X_batch, y_batch) < min:
                    #     min = self.cost_fn(X_batch, y_batch)
                    # if self.cost_fn(X_batch, y_batch) > max:
                    #     max = self.cost_fn(X_batch, y_batch)
                    # print(f'Epoch: {epoch} Loss: {self.cost_fn(X_batch, y_batch)}')
            # print(f'Min: {min} Max: {max}')

        elif self.optimizer == 'batch':
            for epoch in range(self.epochs):
                self.forward(X)
                self.dJdW = self.backward(X, y)
                for i in range(self.hidden_layers):
                    self.model[i] -= self.lr * self.dJdW[i]
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)}')

        elif self.optimizer == 'sgd':
            for epoch in range(self.epochs):
                for i in range(X.shape[0]):
                    
                    X_single = X[i: i+1]
                    y_single = y[i: i+1]

                    self.forward(X_single)

                    self.dJdW = self.backward(X_single, y_single)
                    
                    for i in range(self.hidden_layers):
                        self.model[i] -= self.lr * self.dJdW[i]
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)}')

    def get_weights(self):
        return self.model

    def gradient_check(self, X, y):
        weights = self.get_weights()
        gradients = []
        epsilon = 1e-7  # Smaller epsilon for better precision
        self.forward(X)  # Ensure the forward pass is done before backward
        self.dJdW = self.backward(X, y)
        print(len(weights), len(self.dJdW))
        for i in range(len(weights)):
            gradients.append(np.zeros(weights[i].shape))
            it = np.nditer(weights[i], flags=['multi_index'], op_flags=['readwrite'])
            while not it.finished:
                idx = it.multi_index
                old_value = weights[i][idx]
                
                weights[i][idx] = old_value + epsilon
                loss_plus = self.cost_fn(X, y)
                
                weights[i][idx] = old_value - epsilon
                loss_minus = self.cost_fn(X, y)
                
                weights[i][idx] = old_value  # restore original value
                
                gradients[i][idx] = (loss_plus - loss_minus) / (2 * epsilon)
                it.iternext()

        print("Checking the gradients")
        for i in range(len(weights)):
            rel_error = np.linalg.norm(gradients[i] - self.dJdW[i]) / (np.linalg.norm(gradients[i]) + np.linalg.norm(self.dJdW[i]))
            print(f"Layer {i}: Relative Error = {rel_error}")
            print(f"  Numerical grad shape: {gradients[i].shape}, Backprop grad shape: {self.dJdW[i].shape}")
            print(f"  Numerical grad norm: {np.linalg.norm(gradients[i])}, Backprop grad norm: {np.linalg.norm(self.dJdW[i])}")
            print(f"  Allclose: {np.allclose(gradients[i], self.dJdW[i], rtol=1e-5, atol=1e-8)}")

# ... (rest of the code remains the same)
        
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
# data = data.drop(columns=['Id'])
# print(data.info())

normalized_data = NormalizeAndStandardize(data)
normalized_data['quality'] = data['quality']
data = normalized_data

labels = data.columns
print(labels)
y = data['quality']
y = pd.get_dummies(y)
# print(y)
X = data.drop(columns=['quality'])

X = X.to_numpy()
# y = y.to_numpy().reshape(-1, 1)
y = y.to_numpy()

mlp = MLP(lr = 0.01, activation = 'sigmoid', optimizer = 'mini-batch', hidden_layers = 3, neurons_per_layer = [10, 20, 10], batch_size = 32, epochs = 100, classification=True)
mlp.fit(X, y)
mlp.gradient_check(X, y)

print('Predicting the values')

print(mlp.predict(X[30:30+1]))
print(y[30])
print(mlp.cost_fn(X[30:31], y))