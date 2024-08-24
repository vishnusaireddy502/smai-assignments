import numpy as np
import models.linear_regression.linear_regression as a1
import pandas as pd
import matplotlib.pyplot as plt
import os

data = pd.read_csv(r'data\external\regularisation.csv')

print("shape iof data:- ",data['x'].shape)

# Splitting the data into train and test sets


X = data['x'].values
y = data['y'].values

X = X.reshape(-1, 1)
y = y.reshape(-1, 1)


train_ratio = 0.8
train_size = int(train_ratio * len(data))

train_X = X[:train_size]
train_y = y[:train_size]

test_X = X[train_size:]
test_y = y[train_size:]

mse = []
variance = []

for i in range(1, 21):
    fig, ax = plt.subplots(2,2)

    linear_regression = a1.LinearRegression(degree=i)
    linear_regression.fit(train_X, train_y)
    print('Degree:', i)
    print('MSE:', linear_regression.MSE())
    mse.append(linear_regression.MSE())
    print('Variance:', linear_regression.Varienace())
    variance.append(linear_regression.Varienace())
    print('Coefficients:', linear_regression.coefficients)
    fig = linear_regression.Plot(fig, ax, mse, variance,maxDegree=20, show=False)
    fig_name = r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\assignments\1\figures\Linreg_regular\linreg_deg_' + f'{i}.jpg'
    fig.savefig(fig_name)
    print('\n')



