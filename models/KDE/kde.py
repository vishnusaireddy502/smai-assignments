import numpy as np
import matplotlib.pyplot as plt

class KDE:
    def __init__(self, kernel='gaussian', bandwidth=1.0):
        """
        Initialize the KDE model with a specified kernel and bandwidth.
        Supported kernels: 'gaussian', 'box', 'triangular'
        """
        self.kernel = kernel
        self.bandwidth = bandwidth
        self.data = None

    def _kernel_function(self, distance):
        """
        Kernel functions for KDE.
        """
        if self.kernel == 'gaussian':
            return np.exp(-0.5 * (distance / self.bandwidth) ** 2) / (self.bandwidth * np.sqrt(2 * np.pi))
        elif self.kernel == 'box':
            return 0.5 * (np.abs(distance) <= self.bandwidth) / self.bandwidth
        elif self.kernel == 'triangular':
            return (1 - np.abs(distance) / self.bandwidth) * (np.abs(distance) <= self.bandwidth) / self.bandwidth
        else:
            raise ValueError("Unsupported kernel. Choose 'gaussian', 'box', or 'triangular'.")

    def fit(self, data):
        """
        Fit the KDE model to the provided data.
        """
        self.data = np.array(data)

    def predict(self, x):
        """
        Predict the density at a given point x.
        """
        x = np.array(x)
        distances = np.linalg.norm(self.data - x, axis=1)
        return np.mean([self._kernel_function(d) for d in distances])

    def visualize(self, x_min, x_max, y_min, y_max, num_points=100):
        """
        Visualize the KDE for 2D data by plotting the density estimation.
        """
        if self.data.shape[1] != 2:
            raise ValueError("Visualization is only supported for 2D data.")
        
        x = np.linspace(x_min, x_max, num_points)
        y = np.linspace(y_min, y_max, num_points)
        X, Y = np.meshgrid(x, y)
        
        Z = np.array([self.predict([xx, yy]) for xx, yy in zip(np.ravel(X), np.ravel(Y))])
        Z = Z.reshape(X.shape)

        plt.contourf(X, Y, Z, cmap="viridis")
        plt.scatter(self.data[:, 0], self.data[:, 1], c='red', s=5)
        plt.colorbar()
        plt.title(f'KDE Density Estimation ({self.kernel.capitalize()} Kernel)')
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.show()

# Example usage:
# data = np.random.rand(100, 2)  # Replace with your data
# kde = KDE(kernel='gaussian', bandwidth=0.2)
# kde.fit(data)
# kde.visualize(0, 1, 0, 1)
