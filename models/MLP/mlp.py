

class MLP:
    def __init__(self, lr = 0.01, activation = 'sigmoid', optimizer = 'sgd', hidden_layers = 2, neurons_per_layer = 10, batch_size = 32, epochs = 100):
        self.lr = lr
        self.activation = activation
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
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
        self.model = []
        for i in range(hidden_layers):
            if i == 0:
                self.model.append(np.random.randn(X.shape[1], neurons_per_layer))
            elif i == hidden_layers - 1:
                self.model.append(np.random.randn(neurons_per_layer, y.shape[1]))
            else:
                self.model.append(np.random.randn(neurons_per_layer, neurons_per_layer))
        self.model = np.array(self.model)

    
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
        
        for i in range(self.hidden_layers):
            if i == 0:
                self.raw_outputs.append( X@ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs[-1]))
            else:
                self.raw_outputs.append( self.outputs[-1] @ self.model[i])
                self.outputs.append(self.activation_fn(self.raw_outputs))
        # return True 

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


             '''

        for i in range(self.hidden_layers - 1, -1, -1):
            if i == self.hidden_layers - 1:
                self.delta.append((self.outputs[-1] - y) * self.activation_derivative(self.raw_outputs[-1]))
            else:
                self.delta.append(self.delta[-1] @ self.model[i + 1].T * self.activation_derivative(self.raw_outputs[i]))
    
        for i in range(self.hidden_layers):
            if i == 0:
                dJdW.append(X.T @ self.delta[i])
            else:
                dJdW.append(self.outputs[i - 1].T @ self.delta[i])
        return dJdW

    def activation_fn(self, x):
        if self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-x))
        elif self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'tanh':
            return np.tanh(x)
        else:
            return x
    
    def activation_derivative(self, z):
        if self.activation == 'sigmoid':
            return np.exp(-z) / (1 + np.exp(-z)) ** 2
        elif self.activation == 'relu':
            return 1 * (z > 0)
        elif self.activation == 'tanh':
            return 1 - z ** 2
        else:
            return z

    def cost_fn(self, X, y):
        return np.sum(self.forward(X) - y) ** 2
        

    def predict(self, X):
        pass
    
    def fit(self, X, y):
        # do forward pass
        # do backward pass to get gradients
        # update weights

        for epoch in range(self.epochs):
            for i in range(0, X.shape[0], self.batch_size):
                X_batch = X[i:i+self.batch_size]
                y_batch = y[i:i+self.batch_size]

                self.forward(X_batch)

                dJdW = self.backward(X_batch, y_batch)
                for i in range(self.hidden_layers):
                    self.model[i] -= self.lr * dJdW[i]
                print(f'Epoch: {epoch} Loss: {self.cost_fn(X_batch, y_batch)}')
            


## testin the model
