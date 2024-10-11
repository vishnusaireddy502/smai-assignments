import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import models.MLP.mlp as mlp


# Load the advertisement.csv file

data = pd.read_csv('data/external/advertisement.csv')

print(data.info())
# print(data.describe())

# Plot the data
# print(data.columns)

X = data.drop('labels', axis=1)
y = data['labels']

X = X.to_numpy()
y = y.to_numpy()

# print(np.unique(X[:, 1]))
# X[:,1] = 
print(pd.get_dummies(X[:,3], drop_first=True))

# print(np.unique(X[:, 3]))


# X[:,3] = np.where(X[:,3] == 'TV', 0, 1)


