
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import models.MLP.mlp as mlp
import wandb

def describe_data(data):
    # print(data.info())
    # print(data.describe())
    mean = data.mean()
    median = data.median()
    mode = data.mode()
    std = data.std()

    print(f'Mean: {mean}')
    print(f'Median: {median}')
    print(f'Mode: {mode}')
    print(f'Standard Deviation: {std}')

    # Plot the data
    # print(data.columns)

    #plot histogram

    data.hist(bins=50, figsize=(20,15))
    plt.show()

def NormalizeAndStandardize(data):
    #fill missing values with mean  
    data = data.fillna(data.mean())

    # Normalize data
    data = (data - data.min()) / (data.max() - data.min())

    # Standardize data
    data = (data - data.mean()) / data.std()

    
    

    return data

def data_partitions(data):
    # Split data into training and testing
    train = data.sample(frac=0.8, random_state=200)
    test = data.drop(train.index)


    return train, test

# Load Housing Data
data = pd.read_csv(r'data\external\HousingData.csv')
# describe_data(data)
# Normalize and Standardize data
data = NormalizeAndStandardize(data)
# Split data into training and testing
# print(data.isnull().sum())
train, test = data_partitions(data)



def test_mlp_for_regression(train, test):
    # Create MLP model
    model = mlp.MLP(lr=1e-5, activation = 'sigmoid', optimizer= 'sgd', hidden_layers=2, neurons_per_layer=[10, 20], batch_size=32, epochs = 100, classification=False)
    X_train = train.drop('MEDV', axis=1)
    y_train = train['MEDV']

    X_train = X_train.to_numpy()
    y_train = y_train.to_numpy()
    y_train = y_train.reshape(-1, 1)

    X_test = test.drop('MEDV', axis=1)
    y_test = test['MEDV']

    X_test = X_test.to_numpy()
    y_test = y_test.to_numpy()
    y_test = y_test.reshape(-1, 1)

    # print('Shape of X_train', X_train.shape)
    # print('shape of y_train',y_train.shape)

    model.fit(X_train, y_train)

test_mlp_for_regression(train, test)
