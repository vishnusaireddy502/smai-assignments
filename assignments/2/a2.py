from models.K_Means.k_means import k_means
import numpy as np
import pyarrow.feather as feather


# Load and prepare data
data = feather.read_feather(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\word-embeddings.feather')
# x = data.iloc[:5,:].to_numpy()
x = data.to_numpy()

# Run K-means
k = k_means(15)

print("shape in k_means.py while passing",x.shape)

k.fit(x)

print(k.InterClusterDistance())

import matplotlib.pyplot as plt

# Determine the range of k values to test
k_values = range(1, 100)
inter_cluster_distances = []

# Run K-means for each k and store the inter-cluster distances
for k_val in k_values:
  kmeans = k_means(k_val)
  kmeans.fit(x)
  inter_cluster_distances.append(kmeans.InterClusterDistance())

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(k_values, inter_cluster_distances, marker='o')
plt.title('K vs Inter-Cluster Distance')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inter-Cluster Distance')
plt.grid(True)
plt.show()

# # Print final centroids
# print("\nFinal Centroids:")
# for i, centroid in enumerate(k.centroids):
#     print(f"Centroid {i}: {centroid[:5]}...")  # Print first 5 elements of each centroid

