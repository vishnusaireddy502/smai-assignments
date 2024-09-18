# import numpy as np
# import pyarrow.feather as feather
# import matplotlib.pyplot as plt
# from models.PCA.pca import PCA
# from models.K_Means.k_means import k_means
# from sklearn.preprocessing import StandardScaler

# # Load the dataset
# data = feather.read_feather('data/external/word-embeddings.feather')
# words = data.iloc[:, 0].values
# embeddings = np.array([np.array(embedding) for embedding in data.iloc[:, 1]])

# print(f"Dataset shape: {embeddings.shape}")

# # Standardize the data
# scaler = StandardScaler()
# embeddings_scaled = scaler.fit_transform(embeddings)

# # Apply PCA (assuming you've already determined the optimal number of dimensions)
# optimal_dimensions = 50  # Adjust this based on your scree plot analysis
# pca = PCA(n_components=optimal_dimensions)
# pca.fit(embeddings_scaled)
# reduced_embeddings = pca.transform(embeddings_scaled)

# print(f"Reduced dataset shape: {reduced_embeddings.shape}")

# # Prepare data for K-means clustering
# data_for_kmeans = np.array(list(zip(words, [emb.tolist() for emb in reduced_embeddings])), dtype=object)

# print("Shape of data_for_kmeans:", data_for_kmeans.shape)
# print("Type of first element in second column:", type(data_for_kmeans[0, 1]))
# print("Length of first element in second column:", len(data_for_kmeans[0, 1]))

# # Ensure we're using only 200 samples
# if data_for_kmeans.shape[0] > 200:
#     data_for_kmeans = data_for_kmeans[:200]

# print("Final shape of data for k-means:", data_for_kmeans.shape)

# # Elbow Method to determine optimal number of clusters
# max_clusters = 20
# inertias = []

# for k in range(1, max_clusters + 1):
#     kmeans = k_means(k)
#     kmeans.fit(data_for_kmeans)
#     inertias.append(kmeans.InterClusterDistance())  # Assuming this is equivalent to inertia

# # Plot Elbow Curve
# plt.figure(figsize=(10, 6))
# plt.plot(range(1, max_clusters + 1), inertias, 'bo-')
# plt.xlabel('Number of Clusters (k)')
# plt.ylabel('Inter-Cluster Distance')
# plt.title('Elbow Method for Optimal k')
# plt.show()

# # Determine kkmeans3 (you may need to adjust this based on the plot)
# kkmeans3 = 9  # This is an example, adjust based on your elbow plot

# # Perform K-means clustering with kkmeans3
# kmeans = k_means(kkmeans3)
# kmeans.fit(data_for_kmeans)

# # Get cluster assignments
# cluster_assignments = kmeans.clusters

# # Print some information about the clustering
# for i in range(kkmeans3):
#     cluster_words = words[cluster_assignments == i]
#     print(f"Cluster {i}: {', '.join(cluster_words[:10])}...")

# print(f"\nInter-cluster distance: {kmeans.InterClusterDistance()}")

# # Visualize clustering results (using first two dimensions for visualization)
# plt.figure(figsize=(12, 8))
# for i in range(kkmeans3):
#     cluster_points = reduced_embeddings[cluster_assignments == i]
#     plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i}', alpha=0.7)

# plt.title(f"K-means Clustering Results (k={kkmeans3})")
# plt.xlabel("First Principal Component")
# plt.ylabel("Second Principal Component")
# plt.legend()
# plt.show()


import numpy as np
import pyarrow.feather as feather
from models.K_Means.k_means import k_means

# Load and prepare data
data = feather.read_feather('data/external/word-embeddings.feather')
x = data.to_numpy()

# Perform K-means clustering
k = 5  # As specified
kmeans = k_means(k)
kmeans.fit(x)

# Display results
print(f"K-means clustering completed with {k} clusters.")
print(f"Inter-cluster distance: {kmeans.InterClusterDistance()}")

print("\nCluster contents:")
for j in range(k):
    cluster_words = kmeans.words[kmeans.clusters == j]
    print(f"Cluster {j}: {', '.join(cluster_words[:])}")