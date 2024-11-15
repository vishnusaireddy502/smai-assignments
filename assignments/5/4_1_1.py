import numpy as np
from sklearn.model_selection import train_test_split

# Parameters
num_sequences = 100_000
min_length = 1
max_length = 16

# Generate the dataset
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

# Convert to numpy arrays for compatibility
sequences = np.array(sequences, dtype=object)  # Using dtype=object for variable-length sequences
labels = np.array(labels)

# Split the dataset into training, validation, and test sets
train_sequences, temp_sequences, train_labels, temp_labels = train_test_split(
    sequences, labels, test_size=0.2, random_state=42
)
val_sequences, test_sequences, val_labels, test_labels = train_test_split(
    temp_sequences, temp_labels, test_size=0.5, random_state=42
)

# Report examples from the generated dataset
print("Examples of sequences and their counts of '1's:")
for i in range(5):  # Show first 5 examples
    print(f"Sequence: {train_sequences[i]}, Count of '1's: {train_labels[i]}")

# Dataset size summary
print("\nDataset Summary:")
print(f"Training set size: {len(train_sequences)}")
print(f"Validation set size: {len(val_sequences)}")
print(f"Test set size: {len(test_sequences)}")
