import numpy as np

class LinearRegression:
    def __init__(self, degree=1, lambd = 0):
        # features = 
        self.lambd = lambd
        self.coefficients = None
        self.bias = None
        self.degree = degree
        

    def fit(self, X, y):
        self.X = X
        self.y = y
        self.X_vector = np.ones((self.X.shape[0], 1))

    
        for i in range(1, self.degree+1):
            self.X_vector = np.hstack((self.X_vector, self.X**i))
        
        self.coefficients = np.zeros((self.X_vector.shape[1],1))

    
        
        delta = self.y - self.X_vector @ self.coefficients
        # print("shape of delta", delta.shape)

        print('coefficients', self.coefficients.shape)
        print('X_vector', self.X_vector.shape)
        print('delta', delta.shape)


        for i in range(1000):
            
            # self.coefficients = self.coefficients + 0.001 * (self.X_vector.T @ delta)
            # delta = self.y - self.X_vector @ self.coefficients  
            gradient = self.X_vector.T @ delta - self.lambd * self.coefficients  # Add regularization term
            self.coefficients = self.coefficients + 0.001 * gradient
            delta = self.y - self.X_vector @ self.coefficients
        

    def predict(self, X):
        X_vector = np.ones((X.shape[0], 1))
        X = X.reshape(-1, 1)
        for i in range(1, self.degree+1):
            X_vector = np.hstack((X_vector, X**i))
        return X_vector @ self.coefficients

    def Varienace(self):
        return np.mean((self.y - np.mean(self.predict(self.X)))**2)
    def MSE(self):
        return np.mean((self.y - self.predict(self.X))**2)

    def standard_deviation(self):
        return np.sqrt(self.Varienace())
    

    def Plot(self, show = True):
        import matplotlib.pyplot as plt
        plt.scatter(self.X, self.y)
        plt.scatter(self.X, self.predict(self.X), color='red') 
        plt.title(f'Linear Regression with degree {self.degree}')
        fig_name = r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\assignments\1\figures\Linreg\linreg_deg_' + f'{self.degree}.jpg'
        plt.savefig(fig_name)

        if show:  
            plt.show()
        plt.close()

        