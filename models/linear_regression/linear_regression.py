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
        predictions = self.predict(self.X)
        return np.var(predictions)

    def MSE(self):
        return np.mean((self.y - self.predict(self.X))**2)

    def standard_deviation(self):
        return np.sqrt(self.Varienace())
    

    def Plot(self,fig, ax, mse, variance, show = True, maxDegree = 10):
        import matplotlib.pyplot as plt
        ax[0,0].scatter(self.X, self.y)
        ax[0,0].scatter(self.X, self.predict(self.X), color='red') 
        ax[0,0].set_title(f'Linear Regression with degree {self.degree}')

        ax[0,1].plot(np.arange(1,self.degree + 1), mse, label='MSE')

        ax[0,1].set_xlabel('Degree')
        ax[0,1].set_ylabel('Error')

        ax[0,1].set_xlim(1,maxDegree)
        ax[0,1].set_title(f'MSE vs Degree')

        ax[1,1].plot(np.arange(1,self.degree + 1), variance, label='Variance')
        ax[1,1].set_xlabel('Degree')
        ax[1,1].set_ylabel('Error')
        ax[1,1].set_title(f'Variance vs Degree')
        # ax[0,1].legend()
        ax[1,1].set_xlim(1,maxDegree)

        
        # plt.title(f'Linear Regression with degree {self.degree}')
        fig_name = r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\assignments\1\figures\Linreg\linreg_deg_' + f'{self.degree}.jpg'
        # plt.savefig(fig_name)
        return fig

        # if show:  
        #     plt.show()
        # plt.close()

        