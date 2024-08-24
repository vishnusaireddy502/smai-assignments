import numpy as np

class LinearRegression:
    def __init__(self, degree=1):
        # features = 
        self.coefficients = None
        self.bias = None
        self.degree = degree
        

    def fit(self, X, y):
        self.X = X
        self.y = y
        self.X_vector = np.ones((self.X.shape[0], 1))

    
        for i in range(1, self.degree+1):
            self.X_vector = np.hstack((self.X_vector, self.X**i))
        
        self.coefficients = np.zeros(self.X_vector.shape[1])
        
        delta = self.y - self.X_vector @ self.coefficients

        for i in range(1000):
            self.coefficients = self.coefficients + 0.000001 * (self.X_vector.T @ delta)
            delta = self.y - self.X_vector @ self.coefficients  
        

    def predict(self, X):
        X_vector = np.ones((X.shape[0], 1))
        X = X.reshape(-1, 1)
        for i in range(1, self.degree+1):
            X_vector = np.hstack((X_vector, X**i))
        return X_vector @ self.coefficients



        