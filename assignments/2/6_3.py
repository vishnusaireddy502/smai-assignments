import numpy as np
import matplotlib.pyplot as plt
from models.PCA.pca import PCA
from models.GMM.gmm import GMM
import pyarrow.feather as feather
from sklearn.preprocessing import StandardScaler

def calculate_bic(gmm, X):
    """Calculate the Bayesian Information Criterion for a GMM."""
    n_samples, n_features = X.shape
    n_components = gmm.n_components
    log_likelihood = gmm.getLikelihood(X)
    n_parameters = n_components * (n_features + 1) * (n_features / 2) + n_components - 1
    return -2 * log_likelihood + np.log(n_samples) * n_parameters

def find_optimal_gmm(X, max_components=20):
    """Find the optimal number of components for GMM using BIC."""
    n_components_range = range(1, max_components + 1)
    bic_scores = []
    
    for n_components in n_components_range:
        gmm = GMM(n_components=n_components)
        gmm.fit(X)
        bic = calculate_bic(gmm, X)
        bic_scores.append(bic)
        print(f"Components: {n_components}, BIC: {bic}")
    
    optimal_n_components = n_components_range[np.argmin(bic_scores)]
    return optimal_n_components, bic_scores

# Load the dataset
data = feather.read_feather('data/external/word-embeddings.feather')
words = data.iloc[:, 0].values
embeddings = np.array([np.array(embedding) for embedding in data.iloc[:, 1]])

# Standardize the data
scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings)

# Perform PCA
pca = PCA(n_components=embeddings_scaled.shape[1])
pca.fit(embeddings_scaled)

# Generate scree plot
# explained_variance_ratio = pca.components.var(axis=1) / np.sum(pca.components.var(axis=1))
# cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

# plt.figure(figsize=(10, 6))
# plt.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, 'bo-')
# plt.xlabel('Number of Components')
# plt.ylabel('Cumulative Explained Variance Ratio')
# plt.title('Scree Plot')
# plt.show()
# plt.close()

# # Determine optimal number of components (e.g., 95% explained variance)
# optimal_components = np.argmax(cumulative_variance_ratio >= 0.95) + 1
# print(f"Optimal number of PCA components: {optimal_components}")

# Reduce dimensionality
reduced_data = pca.transform(embeddings_scaled)[:, :2]

# Find the optimal number of GMM clusters
kgmm3, bic_scores = find_optimal_gmm(reduced_data)

print(f"The optimal number of clusters for 2d (kgmm3) is: {kgmm3}")

# Fit GMM with the optimal number of clusters for 2D data
gmm_2d = GMM(n_components=kgmm3)
gmm_2d.fit(reduced_data)
labels_2d = gmm_2d.predict(reduced_data)

# Print words from each cluster for 2D data
for cluster in range(kgmm3):
    cluster_words = words[labels_2d == cluster]
    print(f"Cluster {cluster} words (2D): {cluster_words}")

# Fit GMM with the optimal number of clusters for 3D data
gmm_3d = GMM(n_components=kgmm3)
gmm_3d.fit(reduced_data)
labels_3d = gmm_3d.predict(reduced_data)

# Print words from each cluster for 3D data
for cluster in range(kgmm3):
    cluster_words = words[labels_3d == cluster]
    print(f"Cluster {cluster} words (3D): {cluster_words}")

# Plot BIC scores
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(bic_scores) + 1), bic_scores, marker='o')
plt.xlabel('Number of components')
plt.ylabel('BIC')
plt.title('BIC Scores for different numbers of GMM components')
plt.show()
plt.close()

# Save the reduced data for future use
np.save('data/interim/pca_reduced_data_2d.npy', reduced_data)




reduced_data = pca.transform(embeddings_scaled)[:, :3]

# Find the optimal number of GMM clusters
kgmm3, bic_scores = find_optimal_gmm(reduced_data)

print(f"The optimal number of clusters for 3d (kgmm3) is: {kgmm3}")

# Plot BIC scores
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(bic_scores) + 1), bic_scores, marker='o')
plt.xlabel('Number of components')
plt.ylabel('BIC')
plt.title('BIC Scores for different numbers of GMM components for 3d')
plt.show()
plt.close()

# Save the reduced data for future use
np.save('data/interim/pca_reduced_data_3d.npy', reduced_data)

# Fit GMM with the optimal number of clusters for 3D data
gmm_3d = GMM(n_components=kgmm3)
gmm_3d.fit(reduced_data)
labels_3d = gmm_3d.predict(reduced_data)

# Print words from each cluster for 3D data
for cluster in range(kgmm3):
    cluster_words = words[labels_3d == cluster]
    print(f"Cluster {cluster} words (3D): {cluster_words}")