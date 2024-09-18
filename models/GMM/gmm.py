import numpy as np
from scipy.stats import multivariate_normal

class GMM:
    def __init__(self, n_components, max_iter=100, tol=1e-3):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None
        self.means = None
        self.covariances = None

    def fit(self, X):
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.full(self.n_components, 1/self.n_components)
        self.means = X[np.random.choice(n_samples, self.n_components, replace=False)]
        self.covariances = [np.eye(n_features) for _ in range(self.n_components)]
        
        log_likelihood = -np.inf
        for iteration in range(self.max_iter):
            # E-step
            responsibilities = self._e_step(X)
            
            # M-step
            self._m_step(X, responsibilities)
            
            # Compute log-likelihood
            new_log_likelihood = self.getLikelihood(X)
            
            # Check for convergence
            if np.abs(new_log_likelihood - log_likelihood) < self.tol:
                break
            
            log_likelihood = new_log_likelihood

    def _e_step(self, X):
        responsibilities = np.zeros((X.shape[0], self.n_components))
        for k in range(self.n_components):
            responsibilities[:, k] = self.weights[k] * multivariate_normal.pdf(X, self.means[k], self.covariances[k] + 1e-6 * np.eye(X.shape[1]))
        responsibilities_sum = responsibilities.sum(axis=1, keepdims=True)
        responsibilities_sum[responsibilities_sum == 0] = 1e-10  # Avoid division by zero
        responsibilities /= responsibilities_sum
        return responsibilities

    def _m_step(self, X, responsibilities):
        N_k = responsibilities.sum(axis=0)
        self.weights = N_k / X.shape[0]
        self.means = np.dot(responsibilities.T, X) / N_k[:, np.newaxis]
        for k in range(self.n_components):
            diff = X - self.means[k]
            self.covariances[k] = np.dot(responsibilities[:, k] * diff.T, diff) / N_k[k] + 1e-6 * np.eye(X.shape[1])

    def getParams(self):
        return {
            'weights': self.weights,
            'means': self.means,
            'covariances': self.covariances
        }

    def getMembership(self, X):
        return self._e_step(X)

    def getLikelihood(self, X):
        likelihood = 0
        for k in range(self.n_components):
            likelihood += self.weights[k] * multivariate_normal.pdf(X, self.means[k], self.covariances[k] + 1e-6 * np.eye(X.shape[1]))
        return np.sum(np.log(likelihood + 1e-10))  # Add small constant to avoid log(0)

    def predict(self, X):
        responsibilities = self._e_step(X)
        return np.argmax(responsibilities, axis=1)