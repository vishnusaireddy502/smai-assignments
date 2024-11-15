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


import models.HMM.hmm as hmm

def extract_mfcc(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T  # Transpose for time x features format

def load_data(dataset_directory):
    data = {digit: [] for digit in range(10)}
    audio_files = glob.glob(os.path.join(dataset_directory, "*.wav"))
    
    for file in audio_files:
        digit = int(os.path.basename(file).split('_')[0])  # Get digit from filename
        mfcc = extract_mfcc(file)
        data[digit].append(mfcc)
    
    return data

# class DigitHMM:
#     def __init__(self, n_components=4, n_iter=100):
#         self.models = {}
#         self.n_components = n_components
#         self.n_iter = n_iter
    
#     def train(self, data):
#         for digit, samples in data.items():
#             lengths = [len(sample) for sample in samples]
#             X = np.concatenate(samples)  # Concatenate all samples of the digit
#             model = hmm.GaussianHMM(n_components=self.n_components, n_iter=self.n_iter, covariance_type="diag")
#             model.fit(X, lengths)
#             self.models[digit] = model
    
#     def predict(self, sample):
#         max_prob, best_digit = float('-inf'), None
#         for digit, model in self.models.items():
#             try:
#                 prob = model.score(sample)
#                 if prob > max_prob:
#                     max_prob, best_digit = prob, digit
#             except:
#                 pass
#         return best_digit

# Load and prepare data
dataset_directory = r"C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\FSDD\recordings"
data = load_data(dataset_directory)

# Split data into train and test sets
train_data = {digit: [] for digit in range(10)}
test_data = {digit: [] for digit in range(10)}
for digit, samples in data.items():
    train_samples, test_samples = train_test_split(samples, test_size=0.2, random_state=42)
    train_data[digit].extend(train_samples)
    test_data[digit].extend(test_samples)

# Train HMMs for each digit
digit_hmm = hmm.DigitHMM(n_components=4, n_iter=100)
digit_hmm.train(train_data)

# Evaluate the model on test data
correct, total = 0, 0
for digit, samples in test_data.items():
    for sample in samples:
        prediction = digit_hmm.predict(sample)
        total += 1
        if prediction == digit:
            correct += 1

print(f"Accuracy: {correct / total * 100:.2f}%")
