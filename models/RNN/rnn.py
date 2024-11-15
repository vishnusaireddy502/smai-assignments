import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.model_selection import train_test_split

import torch.nn.utils.rnn as rnn_utils
from torch.utils.data import DataLoader, Dataset






class RNNCountOnes(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_prob):
        super(RNNCountOnes, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout_prob)
        self.fc = nn.Linear(hidden_size, 1)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x):
        # Initialize hidden state for each sequence
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate RNN
        out, _ = self.rnn(x, h0)  # out: (batch_size, seq_length, hidden_size)
        
        # Use the last time step's output to make the final prediction
        out = out[:, -1, :]       # Get the output of the last time step
        out = self.fc(out)        # Fully connected layer for final count prediction
        return out.squeeze()