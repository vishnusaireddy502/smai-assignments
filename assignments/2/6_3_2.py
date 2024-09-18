
import numpy as np
import matplotlib.pyplot as plt
from models.PCA.pca import PCA
from models.GMM.gmm import GMM
import pyarrow.feather as feather
from sklearn.preprocessing import StandardScaler

def apply_pca_and_gmm(data, n_components, k_gmm):
    # Apply PCA
    pca = PCA(n_components=n_components)
    pca.fit(data)
    reduced_data = pca.transform(data)
    
    # Apply GMM
    gmm = GMM(n_components=k_gmm)
    gmm.fit(reduced_data)
    
    # Get cluster assignments
    cluster_assignments = gmm.predict(reduced_data)
    
    return reduced_data, cluster_assignments, gmm

# Load and preprocess the data
data = feather.read_feather('data/external/word-embeddings.feather')
words = data.iloc[:, 0].values
embeddings = np.array([np.array(embedding) for embedding in data.iloc[:, 1]])

scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings)

# Apply PCA and GMM for 2D and 3D with different kgmm3 values
kgmm3_2d = 4
kgmm3_3d = 5

reduced_data_2d, clusters_2d, gmm_2d = apply_pca_and_gmm(embeddings_scaled, 2, kgmm3_2d)
reduced_data_3d, clusters_3d, gmm_3d = apply_pca_and_gmm(embeddings_scaled, 3, kgmm3_3d)

# Visualize 2D results
plt.figure(figsize=(12, 8))
scatter = plt.scatter(reduced_data_2d[:, 0], reduced_data_2d[:, 1], c=clusters_2d, cmap='viridis', alpha=0.7)
plt.colorbar(scatter)
plt.title(f'2D PCA with GMM Clustering (k={kgmm3_2d})')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.show()
plt.close()

# Visualize 3D results
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(reduced_data_3d[:, 0], reduced_data_3d[:, 1], reduced_data_3d[:, 2], 
                     c=clusters_3d, cmap='viridis', alpha=0.7)
plt.colorbar(scatter)
ax.set_title(f'3D PCA with GMM Clustering (k={kgmm3_3d})')
ax.set_xlabel('First Principal Component')
ax.set_ylabel('Second Principal Component')
ax.set_zlabel('Third Principal Component')
plt.show()
plt.close()

# Print cluster information
for dim, clusters, reduced_data, k in [('2D', clusters_2d, reduced_data_2d, kgmm3_2d), 
                                       ('3D', clusters_3d, reduced_data_3d, kgmm3_3d)]:
    print(f"\n{dim} Clustering Results (k={k}):")
    for i in range(k):
        cluster_words = words[clusters == i]
        cluster_center = reduced_data[clusters == i].mean(axis=0)
        print(f"Cluster {i}:")
        print(f"  Center: {cluster_center}")
        print(f"  Sample words: {', '.join(cluster_words[:10])}")
        print(f"  Size: {sum(clusters == i)}")

# Save reduced datasets
np.save('data/interim/pca_reduced_data_2d.npy', reduced_data_2d)
np.save('data/interim/pca_reduced_data_3d.npy', reduced_data_3d)

# Check PCA
pca_2d = PCA(n_components=2)
pca_3d = PCA(n_components=3)

print("\nPCA Check Results:")
print(f"2D PCA check: {pca_2d.checkPCA(embeddings_scaled)}")
print(f"3D PCA check: {pca_3d.checkPCA(embeddings_scaled)}")