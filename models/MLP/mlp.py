

class MLP:
    def __init__(self, lr = 0.01, activation = 'sigmoid', optimizer = 'sgd', hidden_layers = 2, neurons_per_layer = 10, batch_size = 32, epochs = 100):
        self.lr = lr
        self.activation = activation
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs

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
        self.outputs = []
        for i in range(self.hidden_layers):
            if i == 0:
                self.outputs.append(self.activation_fn(np.dot(X, self.model[i])))
            else:
                self.outputs.append(self.activation_fn(np.dot(self.outputs[-1], self.model[i])))
        return self.outputs[-1]

    def backward(self, X, y):
        
    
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
        return (self.forward(X) - y) ** 2
        

    def predict(self, X):
        pass
    
    def fit(self, X, y):
        pass

