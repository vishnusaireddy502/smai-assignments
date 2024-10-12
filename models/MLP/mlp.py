
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

class MLP:
    def __init__(self, lr = 0.01, activation = 'sigmoid', optimizer = 'sgd', hidden_layers = 2, neurons_per_layer = [10, 10], batch_size = 32, epochs = 100, classification = True, multilabel = False):
        self.lr = lr
        self.activation = activation
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
        self.classification = classification
        self.multilabel = multilabel
    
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
            
            if self.multilabel:
                return self.outputs[-1]
            else:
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

        self.delta = self.delta[::-1]
    
        for i in range(self.hidden_layers):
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
            return np.clip(np.tanh(x), -1, 1)
        else:
            return x
    
    def activation_derivative(self, z):
        if self.activation == 'sigmoid':
            return np.longdouble(np.exp(-z) / (1 + np.exp(-z)) ** 2)

        elif self.activation == 'relu':
            return 1 * (z > 0)

        elif self.activation == 'tanh':
            return np.clip((1 - np.tanh(z) ** 2), 1e-10, 1e10)

        else:
            return z
    def bce_loss(self, X, y):
        y_pred = self.forward(X)
        return -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))

    def mse_loss(self, X, y):
        y_pred = self.forward(X)
        r = np.mean((y - y_pred) ** 2)
        return r.reshape(-1, 1)

    def cost_fn(self, X, y):
        # print("type of self.forward", type(self.forward(X)))
        # print("type of y", type(y))
        return np.longdouble(np.sum(self.forward(X) - y) ** 2)
    def RMSE(self, X, y):
        return np.sqrt(np.mean((self.forward(X) - y) ** 2))

    def R_squared(self, X, y):
        y_pred = self.forward(X)
        y_mean = np.mean(y)
        return 1 - np.sum((y - y_pred) ** 2)/np.sum((y - y_mean) ** 2)
        

    def predict(self, X):
        y_pred = self.forward(X)
        if self.classification:
            return np.argmax(y_pred, axis = 1)

        return self.forward(X)
    
    def fit(self, X, y, plot = False):
        # do forward pass
        # do backward pass to get gradients
        # update weights
        
        if plot:
            self.costs = []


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
                    
                    if plot:
                        self.costs.append(self.cost_fn(X_batch, y_batch))
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)/X.shape[0]}')
            # print(f'Min: {min} Max: {max}')

        elif self.optimizer == 'batch':
            for epoch in range(self.epochs):
                self.forward(X)
                self.dJdW = self.backward(X, y)
                for i in range(self.hidden_layers):
                    self.model[i] -= self.lr * self.dJdW[i]
                if plot:
                    self.costs.append(self.cost_fn(X, y))
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)/X.shape[0]}')

        elif self.optimizer == 'sgd':
            for epoch in range(self.epochs):
                for i in range(X.shape[0]):
                    
                    X_single = X[i: i+1]
                    y_single = y[i: i+1]

                    self.forward(X_single)

                    self.dJdW = self.backward(X_single, y_single)
                    
                    for i in range(self.hidden_layers):
                        self.model[i] -= self.lr * self.dJdW[i]

                    if plot:
                        self.costs.append(self.cost_fn(X_single, y_single))
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X, y)/X.shape[0]}')
        if plot:
            plt.plot(np.arange(len(self.costs)),self.costs)
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('Loss vs Epochs')
            plt.show()

    def get_weights(self):
        return self.model

    def gradient_check(self, X, y):
        weights = self.get_weights()
        gradients = []
        epsilon = 1e-5
        for i in range(self.hidden_layers):
            gradients.append(np.zeros(weights[i].shape))
            for j in range(weights[i].shape[0]):
                for k in range(weights[i].shape[1]):
                    weights[i][j, k] += epsilon
                    loss1 = self.cost_fn(X, y)
                    weights[i][j, k] -= 2* epsilon
                    loss2 = self.cost_fn(X, y)
                    weights[i][j, k] += epsilon
                    gradients[i][j, k] = (loss1 - loss2)/(2*epsilon)
                    # print(f'Gradient: {(loss1 - loss2)/(2*epsilon)}')
                    # print(f'Actual: {self.dJdW[i][j, k]}')
        # print("Gradients: ")
        # print(gradients)
        # print("Actual: ")
        # print(self.dJdW)

        print("Checking the gradients")
        for i in range(self.hidden_layers):
            print(np.allclose(gradients[i], self.dJdW[i], atol = 1e-1))
        
import pandas as pd

def calculate_metrics(y_true, y_pred):
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for i in range(y_true.shape[0]):
        for j in range(y_true.shape[1]):
            if y_true[i,j] == 1 and y_pred[i,j] == 1:
                tp += 1
            elif y_true[i,j] == 0 and y_pred[i, j] == 1:
                fp += 1
            elif y_true[i, j] == 1 and y_pred[i, j] == 0:
                fn += 1
            else:
                tn += 1
    print(f'TP: {tp} FP: {fp} TN: {tn} FN: {fn}')
    precision = tp/(tp + fp + 1e-10)
    recall = tp/(tp + fn + 1e-10)
    f1 = 2*precision*recall/(precision + recall + 1e-10)
    accuracy = (tp + tn)/(tp + tn + fp + fn + 1e-10)
    return f1, precision, recall, accuracy

def NormalizeAndStandardize(data):
    data = data.drop(columns=['Id'])
    labels = data.columns
    data = data.to_numpy()
    for i in range(data.shape[1]):
        # data[:, i] = (data[:, i] - np.mean(data[:, i]))/np.std(data[:, i])
        data[:, i] = (data[:, i] - np.min(data[:, i]))/(np.max(data[:, i]) - np.min(data[:, i]))
    return pd.DataFrame(data, columns=labels)

# ## testin the model
# data = pd.read_csv(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\WineQT.csv')
# # data = data.drop(columns=['Id'])
# # print(data.info())

# normalized_data = NormalizeAndStandardize(data)
# normalized_data['quality'] = data['quality']
# data = normalized_data

# labels = data.columns
# print(labels)
# y = data['quality']
# y = pd.get_dummies(y)
# # print(y)
# X = data.drop(columns=['quality'])

# X = X.to_numpy()
# # y = y.to_numpy().reshape(-1, 1)
# y = y.to_numpy()

# mlp = MLP(lr = 1e-4, activation = 'tanh', optimizer = 'mini-batch', hidden_layers = 2, neurons_per_layer = [10, 20], batch_size = 32, epochs = 100, classification=True)
# mlp.fit(X, y)
# mlp.gradient_check(X, y)

# # print('Predicting the values')

# # y_pred = mlp.forward(X[30:35])
# # print(y_pred)
# # print(y[30:35])

# y_pred_temp = mlp.forward(X)
# # assign 0 to all values except the max value
# y_pred = np.zeros_like(y_pred_temp)
# y_pred[np.arange(len(y_pred_temp)), np.argmax(y_pred_temp, axis=1)] = 1

# y_true = y
# y_true = np.where(y_true == True, 1, 0)



# f1, precision, recall, accuracy = calculate_metrics(y_true, y_pred)

# print(f'F1: {f1} Precision: {precision} Recall: {recall} Accuracy: {accuracy}')
