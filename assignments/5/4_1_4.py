import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# Setting up the directory and import path for models
cwd = os.getcwd()
main_dir = os.path.abspath(cwd)
import sys
sys.path.append(main_dir)
import models.RNN.rnn as RNN

# Function to generate test sequences with specific lengths
def generate_sequences_of_length(length, num_sequences=1000):
    sequences = []
    labels = []
    for _ in range(num_sequences):
        sequence = np.random.randint(0, 2, length)
        count_of_ones = np.sum(sequence)
        sequences.append(sequence)
        labels.append(count_of_ones)
    return sequences, labels

# Function to evaluate the model on sequences of a specific length
def evaluate_on_length(model, sequence_length, num_samples=1000):
    # Generate out-of-distribution (OOD) data
    sequences, labels = generate_sequences_of_length(sequence_length, num_samples)
    
    # Convert to PyTorch tensors
    sequences = [torch.tensor(seq, dtype=torch.float32).unsqueeze(-1) for seq in sequences]  # Add input dimension
    labels = torch.tensor(labels, dtype=torch.float32)
    
    # Pad sequences within a batch and get the sequence lengths
    sequences_padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    sequence_lengths = torch.tensor([sequence_length] * num_samples, dtype=torch.int64)  # All lengths are the same
    
    # Move data to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequences_padded = sequences_padded.to(device)
    labels = labels.to(device)
    
    # Evaluate the model
    model.eval()
    with torch.no_grad():
        outputs = model(sequences_padded)  # Forward pass through model
        mae = torch.mean(torch.abs(outputs - labels)).item()  # Compute MAE
    return mae

# Evaluate model on all sequence lengths from 1 to 32
def evaluate_generalization(model, max_length=32, num_samples=1000):
    sequence_lengths = list(range(1, max_length + 1))
    mae_scores = []

    for length in sequence_lengths:
        mae = evaluate_on_length(model, length, num_samples)
        mae_scores.append(mae)
        print(f"Sequence Length: {length}, MAE: {mae:.4f}")

    # Plot the MAE scores against sequence length
    plt.figure(figsize=(10, 6))
    plt.plot(sequence_lengths, mae_scores, marker='o', color='b')
    plt.xlabel("Sequence Length")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.title("MAE of Model on Sequences of Different Lengths")
    plt.grid()
    plt.show()

# Load the best trained model
model = RNN.RNNCountOnes(input_size=1, hidden_size=32, num_layers=2, dropout_prob=0.3)
model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
model.load_state_dict(torch.load("best_model.pth"))

# Evaluate generalization to different sequence lengths
evaluate_generalization(model, max_length=32, num_samples=1000)
