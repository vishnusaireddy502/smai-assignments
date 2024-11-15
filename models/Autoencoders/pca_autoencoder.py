import numpy as np

class PcaAutoencoder:
    def __init__(self, n_components):
        """
        Initialize the PcaAutoencoder with the number of principal components.
        """
        self.n_components = n_components
        self.mean = None
        self.components = None  # Eigenvectors (principal components)

    def fit(self, X):
        """
        Fit the PCA model on the data to find principal components.
        Parameters:
            X (numpy.ndarray): Input data matrix of shape (n_samples, n_features)
        """
        # Step 1: Center the data
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        
        # Step 2: Compute the covariance matrix
        covariance_matrix = np.cov(X_centered, rowvar=False)
        
        # Step 3: Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        
        # Step 4: Sort eigenvalues and eigenvectors by descending eigenvalues
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        
        # Step 5: Select the top 'n_components' eigenvectors
        self.components = eigenvectors[:, :self.n_components]

    def encode(self, X):
        """
        Reduce the dimensionality of X using the learned principal components.
        Parameters:
            X (numpy.ndarray): Input data matrix of shape (n_samples, n_features)
        Returns:
            numpy.ndarray: Encoded data matrix of shape (n_samples, n_components)
        """
        # Center the data
        X_centered = X - self.mean
        
        # Project onto the principal components
        return np.dot(X_centered, self.components)

    def forward(self, X):
        """
        Reconstruct the data from the reduced representation.
        Parameters:
            X (numpy.ndarray): Input data matrix of shape (n_samples, n_features)
        Returns:
            numpy.ndarray: Reconstructed data matrix of shape (n_samples, n_features)
        """
        # Encode the input data to get reduced representation
        X_encoded = self.encode(X)
        
        # Reconstruct the data by projecting back to the original space
        return np.dot(X_encoded, self.components.T) + self.mean
