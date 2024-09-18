
import numpy as np
import pyarrow.feather as feather
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Load the data
data = feather.read_feather('data/external/word-embeddings.feather')
words = data.iloc[:, 0].values
embeddings = np.stack(data.iloc[:, 1].values)

# Function to fit GMM and calculate BIC and AIC
def fit_gmm(n_components, covariance_type='full'):
    gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type, random_state=42)
    gmm.fit(embeddings)
    return gmm, gmm.bic(embeddings), gmm.aic(embeddings)

# Range of cluster numbers to try
n_components_range = range(2, 21)

# Lists to store the results
bic_scores = []
aic_scores = []

# Fit GMM for different numbers of clusters
for n_components in n_components_range:
    gmm, bic, aic = fit_gmm(n_components)
    bic_scores.append(bic)
    aic_scores.append(aic)
    print(f"Completed GMM fitting for {n_components} components")

# Plot BIC and AIC scores
plt.figure(figsize=(10, 5))
plt.plot(n_components_range, bic_scores, label='BIC')
plt.plot(n_components_range, aic_scores, label='AIC')
plt.xlabel('Number of components')
plt.ylabel('Score')
plt.legend()
plt.title('BIC and AIC Scores vs. Number of GMM Components')
plt.savefig(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\assignments\2\figures/gmm_bic_aic_scores.png')
plt.close()

# Find the optimal number of components
optimal_n_components_bic = n_components_range[np.argmin(bic_scores)]
optimal_n_components_aic = n_components_range[np.argmin(aic_scores)]

print(f"Optimal number of components according to BIC: {optimal_n_components_bic}")
print(f"Optimal number of components according to AIC: {optimal_n_components_aic}")

# Fit the final GMM model with the optimal number of components (using BIC)
final_gmm, _, _ = fit_gmm(optimal_n_components_bic)

# Get cluster assignments
cluster_assignments = final_gmm.predict(embeddings)

# Print some sample words from each cluster
for cluster in range(optimal_n_components_bic):
    cluster_words = words[cluster_assignments == cluster]
    print(f"\nCluster {cluster}: {', '.join(cluster_words[:])}")

# Calculate silhouette score
silhouette_avg = silhouette_score(embeddings, cluster_assignments)
print(f"\nSilhouette Score: {silhouette_avg}")