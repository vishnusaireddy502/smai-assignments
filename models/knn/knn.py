from collections import Counter
import numpy as np

class KNN:
    def __init__(self, k, p):
        self.p = p
        self.k = k
    
    def fit(self, X, y):
        self.X = X
        self.y = y

    def predict(self, x_pred):
        y_pred = []
        # x_pred = np.array(x_pred).reshape(1, -1)
        # print('x_pred:', x_pred.shape)
        # print('X:', self.X.shape)
        result = self.X - x_pred
        result = np.sum(result**self.p, axis=1)
        
        result = result**(1/self.p)

        # print('result:', result[0])

        
        result = result.tolist()
        result_sorted = sorted(result)
        # print('result:', result)
        # print('result_sorted:', result_sorted)

        # result_sorted = result_sorted.



        for i in range(self.k):
            index = result.index(result_sorted[i])
            y_pred.append(self.y[index])
        y_pred = Counter(y_pred)

        max = -100000
        # print('y_pred:', y_pred)

        for key, value in y_pred.items():
            if value > max:
                max = value
                y_pred = key
        return y_pred


