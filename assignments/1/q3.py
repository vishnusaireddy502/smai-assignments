import numpy as np
import models.linear_regression.linear_regression as a1
import pandas as pd
import os

data = pd.read_csv(r'data\external\linreg.csv')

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


for i in range(1, 11):
    linear_regression = a1.LinearRegression(degree=i)
    linear_regression.fit(train_X, train_y)
    print('Degree:', i)
    print('MSE:', linear_regression.MSE())
    print('Variance:', linear_regression.Varienace())
    print('Coefficients:', linear_regression.coefficients)
    linear_regression.Plot(show=False)
    print('\n')

# print('MSE:-',linear_regression.MSE())
# print('Variance:-',linear_regression.Varienace())
# print('Coefficients:-',linear_regression.coefficients)
# linear_regression.Plot()

# print(linear_regression.predict(np.array([5,2]))) 

