import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.model_selection import train_test_split

import torch.nn.utils.rnn as rnn_utils
from torch.utils.data import DataLoader, Dataset

# Hyperparameters
input_size = 1         # Each bit is a single input feature (0 or 1)
hidden_size = 32       # Size of RNN hidden layer (experiment with different values)
num_layers = 2         # Number of RNN layers (experiment with different values)
dropout_prob = 0.3     # Dropout probability
learning_rate = 0.001  # Learning rate
num_epochs = 10        # Number of epochs
batch_size = 64        # Batch size

# Dataset preparation
# Dataset definition remains the same
class BitSequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = torch.tensor(self.sequences[idx], dtype=torch.float32).unsqueeze(-1)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return sequence, label

# Custom collate function to pad sequences within a batch
def collate_fn(batch):
    sequences, labels = zip(*batch)
    # Pad sequences to the maximum length in the batch
    padded_sequences = rnn_utils.pad_sequence(sequences, batch_first=True)
    labels = torch.stack(labels)  # Stack labels into a tensor
    return padded_sequences, labels


# RNN Model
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

# Function to train the model
def train_model(model, train_loader, criterion, optimizer):
    model.train()
    for sequences, labels in train_loader:
        sequences, labels = sequences.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return loss.item()

# Function to evaluate the model
def evaluate_model(model, data_loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for sequences, labels in data_loader:
            sequences, labels = sequences.to(device), labels.to(device)
            
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            
            # Accuracy based on rounded outputs
            predictions = torch.round(outputs)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total * 100
    return avg_loss, accuracy

# Generate dataset
# Parameters
num_sequences = 100_000
min_length = 1
max_length = 16

# Generate the dataset using lists to handle variable lengths
sequences = []
labels = []

for _ in range(num_sequences):
    # Random sequence length between min_length and max_length
    length = np.random.randint(min_length, max_length + 1)
    # Generate random binary sequence of this length
    sequence = np.random.randint(0, 2, length)
    # Count of '1's in the sequence
    count_of_ones = np.sum(sequence)
    # Store sequence and label
    sequences.append(sequence)
    labels.append(count_of_ones)

# Split into training, validation, and test sets
train_sequences, temp_sequences, train_labels, temp_labels = train_test_split(
    sequences, labels, test_size=0.2, random_state=42
)
val_sequences, test_sequences, val_labels, test_labels = train_test_split(
    temp_sequences, temp_labels, test_size=0.5, random_state=42
)

# # Split into training, validation, and test sets (80%, 10%, 10%)
# train_sequences, val_sequences, test_sequences = np.split(sequences, [int(.8*len(sequences)), int(.9*len(sequences))])
# train_labels, val_labels, test_labels = np.split(labels, [int(.8*len(labels)), int(.9*len(labels))])



train_dataset = BitSequenceDataset(train_sequences, train_labels)
val_dataset = BitSequenceDataset(val_sequences, val_labels)
test_dataset = BitSequenceDataset(test_sequences, test_labels)

# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=batch_size)
# test_loader = DataLoader(test_dataset, batch_size=batch_size)


# DataLoader with the custom collate function
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn)

# Initialize model, loss, and optimizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = RNNCountOnes(input_size, hidden_size, num_layers, dropout_prob).to(device)
criterion = nn.MSELoss()  # Mean Squared Error Loss for regression
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    train_loss = train_model(model, train_loader, criterion, optimizer)
    val_loss, val_accuracy = evaluate_model(model, val_loader, criterion)
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")

# Final evaluation on test set
test_loss, test_accuracy = evaluate_model(model, test_loader, criterion)
print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")
