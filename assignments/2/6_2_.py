import numpy as np
import pyarrow.feather as feather
import matplotlib.pyplot as plt
from models.PCA.pca import PCA
from models.K_Means.k_means import k_means
from sklearn.preprocessing import StandardScaler

# Load the dataset
data = feather.read_feather('data/external/word-embeddings.feather')
words = data.iloc[:, 0].values
embeddings = np.array([np.array(embedding) for embedding in data.iloc[:, 1]])

print(f"Dataset shape: {embeddings.shape}")

# Standardize the data
scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings)

# Step 1: Generate Scree Plot
n_components = min(embeddings.shape[0], embeddings.shape[1])
explained_variance_ratios = []

for n in range(1, n_components + 1):
    pca = PCA(n_components=n)
    pca.fit(embeddings_scaled)
    transformed_data = pca.transform(embeddings_scaled)
    variance = np.var(transformed_data, axis=0)
    explained_variance_ratios.append(np.sum(variance) / np.sum(np.var(embeddings_scaled, axis=0)))

# Plot Scree Plot
plt.figure(figsize=(10, 6))
plt.plot(range(1, n_components + 1), explained_variance_ratios, 'bo-')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.title('Scree Plot')
plt.show()

# Determine optimal number of dimensions (you need to choose this based on the scree plot)
optimal_dimensions = 50  # Adjust this based on your interpretation of the scree plot

# Apply PCA with optimal dimensions
pca = PCA(n_components=optimal_dimensions)
pca.fit(embeddings_scaled)
reduced_embeddings = pca.transform(embeddings_scaled)

print(f"Reduced dataset shape: {reduced_embeddings.shape}")

# Prepare data for K-means clustering
data_for_kmeans = np.array(list(zip(words, [emb.tolist() for emb in reduced_embeddings])), dtype=object)

print("Shape of data_for_kmeans:", data_for_kmeans.shape)
print("Type of first element in second column:", type(data_for_kmeans[0, 1]))
print("Length of first element in second column:", len(data_for_kmeans[0, 1]))

# Step 2: Elbow Method to determine optimal number of clusters
max_clusters = 100
inertias = []

for k in range(1, max_clusters + 1):
    kmeans = k_means(k)
    kmeans.fit(data_for_kmeans)
    inertias.append(kmeans.InterClusterDistance())

# Plot Elbow Curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, max_clusters + 1), inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inter-Cluster Distance')
plt.title('Elbow Method for Optimal k')
plt.show()

# Determine kkmeans3 (you need to choose this based on the elbow curve)
kkmeans3 = 9  # Adjust this based on your interpretation of the elbow curve

# Step 3: Perform K-means clustering with kkmeans3
kmeans = k_means(kkmeans3)
kmeans.fit(data_for_kmeans)

# Get cluster assignments
cluster_assignments = kmeans.clusters

# Print some information about the clustering
for i in range(kkmeans3):
    cluster_words = words[cluster_assignments == i]
    print(f"Cluster {i}: {', '.join(cluster_words[:])}")

print(f"\nInter-cluster distance: {kmeans.InterClusterDistance()}")

# Visualize clustering results (using first two dimensions for visualization)
plt.figure(figsize=(12, 8))
for i in range(kkmeans3):
    cluster_points = reduced_embeddings[cluster_assignments == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i}', alpha=0.7)

plt.title(f"K-means Clustering Results (k={kkmeans3})")
plt.xlabel("First Principal Component")
plt.ylabel("Second Principal Component")
plt.legend()
plt.show()