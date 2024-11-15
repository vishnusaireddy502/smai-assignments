import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np

import os
cwd = os.getcwd()
main_dir = os.path.join(cwd)
main_dir = os.path.abspath(main_dir)
import sys
sys.path.append(os.path.join(main_dir))
# from models import KDE
import models.RNN.rnn as RNN

# Define the Mean Absolute Error function
def mean_absolute_error(y_true, y_pred):
    return torch.mean(torch.abs(y_true - y_pred)).item()

# Define the random baseline function
def random_baseline(labels, min_value=0, max_value=16):
    random_predictions = torch.randint(min_value, max_value + 1, labels.shape, dtype=torch.float32)
    return mean_absolute_error(labels, random_predictions)

# Training loop
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    best_val_mae = float("inf")
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        # Training phase
        for sequences, labels, sequence_lengths in train_loader:
            sequences, labels = sequences.to(device), labels.to(device)

            # Forward pass
            outputs = model(sequences, sequence_lengths)
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)

        # Calculate training loss
        train_loss /= len(train_loader.dataset)
        
        # Validation phase
        model.eval()
        val_mae = 0.0
        with torch.no_grad():
            for sequences, labels, sequence_lengths in val_loader:
                sequences, labels = sequences.to(device), labels.to(device)

                # Forward pass
                outputs = model(sequences, sequence_lengths)
                val_mae += mean_absolute_error(labels, outputs) * labels.size(0)

        # Calculate validation MAE
        val_mae /= len(val_loader.dataset)

        # Random baseline MAE for comparison
        random_baseline_mae = random_baseline(torch.tensor(val_loader.dataset.labels))

        # Print epoch summary
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"Train Loss: {train_loss:.4f}, Validation MAE: {val_mae:.4f}")
        print(f"Random Baseline MAE: {random_baseline_mae:.4f}\n")

        # Save best model based on validation MAE
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), "best_model.pth")

# Initialize model, loss, and optimizer
hidden_size = 32
num_layers = 2
dropout_prob = 0.3
learning_rate = 0.001
num_epochs = 10

model = RNN.RNNCountOnes(input_size=1, hidden_size=hidden_size, num_layers=num_layers, dropout_prob=dropout_prob)
criterion = nn.L1Loss()  # MAE Loss
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Train the model and evaluate on validation set
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=num_epochs)
