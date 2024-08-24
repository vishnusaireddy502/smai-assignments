import numpy as np
import models.linear_regression.linear_regression as a1
import pandas as pd

data = pd.read_csv(r'data\external\linreg.csv')


X = np.arange(10)
y = 2*X + 1
X = X.reshape(-1, 1)

linear_regression = a1.LinearRegression(degree=2)
linear_regression.fit(X, y)

# print(np.array([5]).reshape(-1, 1))


print(linear_regression.predict(np.array([5,2]))) # Expected output: 11.0