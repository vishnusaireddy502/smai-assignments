import os
import glob
import numpy as np
import librosa
from hmmlearn import hmm
from sklearn.model_selection import train_test_split

cwd = os.getcwd()
main_dir = os.path.join(cwd)
main_dir = os.path.abspath(main_dir)
import sys
sys.path.append(os.path.join(main_dir))

from models.HMM.hmm import DigitHMM




def evaluate_accuracy(model, test_data):
    correct, total = 0, 0
    for digit, samples in test_data.items():
        for sample in samples:
            prediction = model.predict(sample)
            total += 1
            if prediction == digit:
                correct += 1
    return correct / total * 100



dataset_directory = "path/to/Free-Spoken-Digit-Dataset"
data = load_data(dataset_directory)

# Split data into train and test sets
train_data = {digit: [] for digit in range(10)}
test_data = {digit: [] for digit in range(10)}
for digit, samples in data.items():
    train_samples, test_samples = train_test_split(samples, test_size=0.2, random_state=42)
    train_data[digit].extend(train_samples)
    test_data[digit].extend(test_samples)

# Train HMMs for each digit
digit_hmm = DigitHMM(n_components=4, n_iter=100)
digit_hmm.train(train_data)

# Evaluate accuracy on provided test set
print("Evaluating accuracy on the provided test set...")
test_accuracy = evaluate_accuracy(digit_hmm, test_data)
print(f"Accuracy on provided test set: {test_accuracy:.2f}%")

# Record and test personal recordings (assume saved in personal_dataset_directory)
personal_dataset_directory = "path/to/Personal-Digit-Recordings"
personal_data = load_data(personal_dataset_directory)

print("Evaluating accuracy on personal recordings...")
personal_accuracy = evaluate_accuracy(digit_hmm, personal_data)
print(f"Accuracy on personal recordings: {personal_accuracy:.2f}%")

# Compare performance on provided test set and personal recordings
print("\nPerformance Comparison:")
print(f"Provided Test Set Accuracy: {test_accuracy:.2f}%")
print(f"Personal Recordings Accuracy: {personal_accuracy:.2f}%")