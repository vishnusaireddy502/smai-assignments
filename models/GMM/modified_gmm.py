import numpy as np
import pyarrow.feather as feather
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.special import logsumexp

class GMM:
    def __init__(self, n_components, max_iter=100, tol=1e-3, reg_covar=1e-6):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.weights = None
        self.means = None
        self.precisions_cholesky = None

    def fit(self, X):
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.full(self.n_components, 1/self.n_components)
        self.means = X[np.random.choice(n_samples, self.n_components, replace=False)]
        self.precisions_cholesky = np.array([np.eye(n_features) for _ in range(self.n_components)])
        
        log_likelihood = -np.inf
        for iteration in range(self.max_iter):
            prev_log_likelihood = log_likelihood
            
            # E-step
            log_prob_norm, log_resp = self._e_step(X)
            
            # M-step
            self._m_step(X, log_resp)
            
            # Compute log-likelihood
            log_likelihood = log_prob_norm.mean()
            
            # Check for convergence
            if abs(log_likelihood - prev_log_likelihood) < self.tol:
                break
        
        return self

    def _e_step(self, X):
        weighted_log_prob = self._estimate_weighted_log_prob(X)
        log_prob_norm = logsumexp(weighted_log_prob, axis=1)
        log_resp = weighted_log_prob - log_prob_norm[:, np.newaxis]
        return log_prob_norm, log_resp

    def _m_step(self, X, log_resp):
        n_samples, _ = X.shape
        resp = np.exp(log_resp)
        self.weights = resp.sum(axis=0) / n_samples
        self.means = np.dot(resp.T, X) / resp.sum(axis=0)[:, np.newaxis]
        for k in range(self.n_components):
            diff = X - self.means[k]
            cov = np.dot(resp[:, k] * diff.T, diff) / resp[:, k].sum()
            cov += self.reg_covar * np.eye(cov.shape[0])
            self.precisions_cholesky[k] = np.linalg.cholesky(np.linalg.inv(cov)).T

    def _estimate_weighted_log_prob(self, X):
        return self._estimate_log_prob(X) + np.log(self.weights)

    def _estimate_log_prob(self, X):
        n_samples, n_features = X.shape
        n_components = self.n_components
        log_prob = np.empty((n_samples, n_components))
        
        for k, (mu, prec_chol) in enumerate(zip(self.means, self.precisions_cholesky)):
            y = np.dot(X, prec_chol) - np.dot(mu, prec_chol)
            log_prob[:, k] = np.sum(np.square(y), axis=1)
        
        log_det = np.sum(np.log(self.precisions_cholesky.diagonal(axis1=1, axis2=2)), axis=1)
        return -0.5 * (n_features * np.log(2 * np.pi) + log_prob) + log_det

    def predict(self, X):
        log_prob_norm, log_resp = self._e_step(X)
        return log_resp.argmax(axis=1)

# Load and prepare data
data = feather.read_feather(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\word-embeddings.feather')
words = data.iloc[:, 0].values
X = np.array([np.array(embedding) for embedding in data.iloc[:, 1]])

print(f"Original data shape: {X.shape}")

# Normalize the data
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X)

# Reduce dimensionality with PCA
n_components = 100  # You can adjust this value
pca = PCA(n_components=n_components, random_state=42)
X_reduced = pca.fit_transform(X_normalized)

print(f"Reduced data shape: {X_reduced.shape}")
print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.2f}")

# Function to compute average log-likelihood
def compute_avg_log_likelihood(gmm, X):
    log_prob_norm, _ = gmm._e_step(X)
    return log_prob_norm.mean()

# Run GMM for different numbers of components
n_components_range = range(2, 21, 2)  # Adjusted range
log_likelihoods = []

for n_components in n_components_range:
    gmm = GMM(n_components=n_components, max_iter=100, tol=1e-3, reg_covar=1e-6)
    gmm.fit(X_reduced)
    avg_log_likelihood = compute_avg_log_likelihood(gmm, X_reduced)
    log_likelihoods.append(avg_log_likelihood)
    print(f"Components: {n_components}, Avg Log-Likelihood: {avg_log_likelihood}")

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(n_components_range, log_likelihoods, marker='o')
plt.title('Number of Components vs Average Log-Likelihood')
plt.xlabel('Number of Components')
plt.ylabel('Average Log-Likelihood')
plt.grid(True)
plt.show()

# Find the optimal number of components
optimal_components = n_components_range[np.argmax(log_likelihoods)]
print(f"Optimal number of components: {optimal_components}")

# Fit the GMM with the optimal number of components
optimal_gmm = GMM(n_components=optimal_components, max_iter=100, tol=1e-3, reg_covar=1e-6)
optimal_gmm.fit(X_reduced)

# Predict cluster assignments
cluster_assignments = optimal_gmm.predict(X_reduced)

# Print some example words from each cluster
for cluster in range(optimal_components):
    cluster_words = words[cluster_assignments == cluster]
    print(f"Cluster {cluster}: {', '.join(cluster_words[:10])}")