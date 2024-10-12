import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import models.MLP.mlp as mlp
import wandb

class AutoEncoder:
    def __init__(self, input_size, hidden_size, output_size, lr, epochs):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.lr = lr
        self.epochs = epochs

        # Define the architecture
        neurons_per_layer = [input_size, hidden_size, output_size, hidden_size, input_size]
        self.neurons_per_layer = neurons_per_layer

        # Initialize the MLP model
        self.model = mlp.MLP(lr=lr, neurons_per_layer=neurons_per_layer, epochs=epochs, optimizer='mini-batch', activation='tanh')

    def fit(self, X):
        # Fit the model to learn from input data
        self.model.fit(X, X)

    def get_latent_representation(self, X):
        """
        Perform a forward pass to get the latent (bottleneck) representation.
        """
        # Perform a forward pass through the layers up to the bottleneck layer
        latent_representation = X
        for i in range(len(self.neurons_per_layer)//2):  # Forward pass to the bottleneck layer
            latent_representation = self.model.activation_fn(latent_representation @ self.model.model[i])
        
        return latent_representation

        
