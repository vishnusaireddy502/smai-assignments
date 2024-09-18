import numpy as np
import matplotlib.pyplot as plt
import pyarrow.feather as feather
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler

# Load and preprocess the data
data = feather.read_feather('data/external/word-embeddings.feather')
words = data.iloc[:, 0].values
embeddings = np.array([np.array(embedding) for embedding in data.iloc[:, 1]])

scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings)

# Function to perform hierarchical clustering and plot dendrogram
def plot_dendrogram(X, linkage_method, distance_metric='euclidean', title=''):
    dist_matrix = pdist(X, metric=distance_metric)
    linkage_matrix = hierarchy.linkage(dist_matrix, method=linkage_method)
    
    plt.figure(figsize=(15, 10))
    hierarchy.dendrogram(linkage_matrix)
    plt.title(f'Hierarchical Clustering Dendrogram\n{title}')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.show()
    plt.close()
    
    return linkage_matrix

# Experiment with different linkage methods and distance metrics
linkage_methods = ['single', 'complete', 'average', 'ward']
distance_metrics = ['euclidean', 'cityblock', 'cosine']

for method in linkage_methods:
    for metric in distance_metrics:
        plot_dendrogram(embeddings_scaled, method, metric, 
                        f'Method: {method}, Metric: {metric}')
        print(f"Generated dendrogram for {method} linkage with {metric} distance")

# Assume kbest1 (from K-means) and kbest2 (from GMM) are given
kbest1 = 4  # Replace with your actual value
kbest2 = 5  # Replace with your actual value

# Choose the best linkage method based on your observations
best_linkage_method = 'ward'  # Replace with your chosen method

# Perform clustering with the best method and Euclidean distance
dist_matrix = pdist(embeddings_scaled, metric='euclidean')
linkage_matrix = hierarchy.linkage(dist_matrix, method=best_linkage_method)

# Cut the dendrogram to get clusters
clusters_kbest1 = hierarchy.fcluster(linkage_matrix, kbest1, criterion='maxclust')
clusters_kbest2 = hierarchy.fcluster(linkage_matrix, kbest2, criterion='maxclust')

# Function to print cluster information
def print_cluster_info(clusters, k):
    print(f"\nClustering Results (k={k}):")
    for i in range(1, k+1):  # fcluster uses 1-indexed labels
        cluster_words = words[clusters == i]
        print(f"Cluster {i}:")
        print(f"  Sample words: {', '.join(cluster_words[:10])}")
        print(f"  Size: {sum(clusters == i)}")

# Print cluster information
print_cluster_info(clusters_kbest1, kbest1)
print_cluster_info(clusters_kbest2, kbest2)

# Save cluster assignments
np.save('data/interim/hierarchical_clusters_kbest1.npy', clusters_kbest1)
np.save('data/interim/hierarchical_clusters_kbest2.npy', clusters_kbest2)

print("\nHierarchical clustering analysis complete. Please check the 'figures' directory for dendrograms.")