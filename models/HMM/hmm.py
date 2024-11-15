import os
import glob
import numpy as np
import librosa
from hmmlearn import hmm
from sklearn.model_selection import train_test_split

class DigitHMM:
    def __init__(self, n_components=4, n_iter=100):
        self.models = {}
        self.n_components = n_components
        self.n_iter = n_iter
    
    def train(self, data):
        for digit, samples in data.items():
            lengths = [len(sample) for sample in samples]
            X = np.concatenate(samples)  # Concatenate all samples of the digit
            model = hmm.GaussianHMM(n_components=self.n_components, n_iter=self.n_iter, covariance_type="diag")
            model.fit(X, lengths)
            self.models[digit] = model
    
    def predict(self, sample):
        max_prob, best_digit = float('-inf'), None
        for digit, model in self.models.items():
            try:
                prob = model.score(sample)
                if prob > max_prob:
                    max_prob, best_digit = prob, digit
            except:
                pass
        return best_digit
