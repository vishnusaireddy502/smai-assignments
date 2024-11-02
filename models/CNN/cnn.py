import numpy as np
import torch

class CNN(torch.nn.Module):
    def __init__(self, task='regression', activation='relu', no_of_cnn=1, lr=0.001):
        super().__init__()
        print('CNN')
        self.conv1 = torch.nn.Conv2d(1, 1, 5, 2)
        self.flatten = torch.nn.Flatten()
        self.task = task
        
        # Calculate the size of the flattened features after conv1
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 128, 128)
            dummy_output = self.flatten(self.conv1(dummy_input))
            flattened_size = dummy_output.shape[1]
        
        if self.task == 'regression':
            print('False')
            self.Linear = torch.nn.Linear(in_features=flattened_size, out_features=1)
        else:
            print('True')
            self.Linear = torch.nn.Linear(in_features=flattened_size, out_features=10)
            self.softmax = torch.nn.Softmax(dim=1)
            # self.Linear = torch.nn.Linear(in_features=flattened_size, out_features=10)

    def forward(self, X):
        if self.task == 'classification':
            return self.softmax(self.Linear(self.flatten(self.conv1(X))))
        return self.Linear(self.flatten(self.conv1(X)))


import torch
import torch.nn as nn

class FlexibleCNN(torch.nn.Module):
    def __init__(self, 
                 task='regression', 
                 activation='relu', 
                 no_of_cnn_layers=1, 
                 lr=0.001, 
                 dropout_rate=0.0,
                 input_channels=1,
                 kernel_size=5,
                 stride=2,
                 initial_channels=1):
        """
        Flexible Convolutional Neural Network with configurable layers
        
        Parameters:
        - task: 'regression' or 'classification'
        - activation: activation function type (currently supports 'relu')
        - no_of_cnn_layers: number of convolutional layers
        - lr: learning rate (not used in the model, but kept for potential optimizer setup)
        - dropout_rate: rate of dropout to apply
        - input_channels: number of input channels (e.g., 1 for grayscale, 3 for RGB)
        - kernel_size: size of convolutional kernel
        - stride: stride for convolution
        - initial_channels: initial number of output channels
        """
        super().__init__()
        
        # Activation function
        self.activation_func = nn.ReLU() if activation == 'relu' else None
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Create convolutional layers
        in_channels = input_channels
        out_channels = initial_channels
        for _ in range(no_of_cnn_layers):
            conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
            self.conv_layers.append(conv_layer)
            in_channels = out_channels
            out_channels *= 2  # Double channels for each layer
        
        # Flatten layer
        self.flatten = nn.Flatten()
        
        # Determine task
        self.task = task
        
        # Calculate the size of the flattened features
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, 128, 128)
            dummy_output = self._forward_features(dummy_input)
            flattened_size = dummy_output.shape[1]
        
        # Output layer based on task
        if self.task == 'regression':
            self.output_layer = nn.Linear(in_features=flattened_size, out_features=1)
        else:
            self.output_layer = nn.Linear(in_features=flattened_size, out_features=10)
            self.softmax = nn.Softmax(dim=1)

    def _forward_features(self, X):
        """
        Forward pass through convolutional layers
        """
        x = X
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
            if self.activation_func:
                x = self.activation_func(x)
            x = self.dropout(x)
        return self.flatten(x)

    def forward(self, X):
        """
        Forward pass through the entire network
        """
        features = self._forward_features(X)
        
        if self.task == 'classification':
            return self.softmax(self.output_layer(features))
        return self.output_layer(features)

# Example usage
if __name__ == "__main__":
    # Regression task with 2 CNN layers and 0.3 dropout
    reg_model = FlexibleCNN(
        task='regression', 
        no_of_cnn_layers=2, 
        dropout_rate=0.3
    )
    
    # Classification task with 3 CNN layers and 0.5 dropout
    clf_model = FlexibleCNN(
        task='classification', 
        no_of_cnn_layers=3, 
        dropout_rate=0.5,
        input_channels=3  # For RGB images
    )
    
    # Test the models with dummy input
    test_input_reg = torch.randn(1, 1, 128, 128)
    test_input_clf = torch.randn(1, 3, 128, 128)
    
    print("Regression Output:", reg_model(test_input_reg))
    print("Classification Output:", clf_model(test_input_clf))