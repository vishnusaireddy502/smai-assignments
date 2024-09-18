# import numpy as np
# import pyarrow.feather as feather


# class k_means:
#     def __init__(self, k):
#         self.k = k
#         self.centroids = None
#         self.clusters = None
#     def fit(self, x):
#         shape = list(x.shape)
#         shape = shape.insert(0, self.k)

#         self.means = np.random.randint(0, x.shape[0], size = self.k)
#         # to ensure unique values of means
#         while len(np.unique(self.means)) < len(self.means):
#           self.means = np.random.randint(0, x.shape[0], size = self.k)
#         self.x = x

#         self.centroids = self.x[self.means]
#         self.clusters = np.zeros(self.x.shape[0])

#         # self.centroid = k random rows in the given sample

#         # print( type(self.centroids))
#         for _ in range(10):
#           for i in range(len(x)):
#             best_dist = float('inf')
#             for j in range(self.k):
#               if best_dist <= np.sum(self.x[i][1] - self.centroids[j][1]):
#                 best_dist = self.x[i][1] - self.centroids[j][1]
#                 self.clusters[i] = j
#           c = 0
#           for j in range(self.k):
#             print(self.x[self.clusters == j][0][1].mean(axis = 0))
#             # print(self.x[self.clusters == j][1].mean(axis = 0))
#             # break
#         print(self.clusters)

          




# k = k_means(2)
# x = feather.read_feather(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\word-embeddings.feather')
# x = x.iloc[:5,:]
# x = x.to_numpy()
 
# k.fit(x) 


import numpy as np
import pyarrow.feather as feather


class k_means:
    def __init__(self, k):
        self.k = k
        self.centroids = None
        self.clusters = None

    def fit(self, x):
        # Extract words and embeddings
        # print("x shape:", x.shape)
        self.words = x[:, 0]
        self.x = np.array([np.array(embedding) for embedding in x[:, 1]])

        self.means = np.random.choice(self.x.shape[0], size=self.k, replace=False)
        self.centroids = self.x[self.means]
        self.clusters = np.zeros(self.x.shape[0], dtype=int)

        # print("self.x shape:", self.x.shape)
        # print(self.x)

        for iteration in range(100):
            for i in range(len(self.x)):
                distances = np.sum((self.x[i] - self.centroids)**2, axis=1)
                self.clusters[i] = np.argmin(distances)

            for j in range(self.k):
                cluster_points = self.x[self.clusters == j]
                if len(cluster_points) > 0:
                    self.centroids[j] = np.mean(cluster_points, axis=0)
            
            # print(f"Iteration {iteration + 1} complete")

        # self.print_clusters()

    def print_clusters(self):
        for j in range(self.k):
            cluster_words = self.words[self.clusters == j]
            print(f"Cluster {j}: {', '.join(cluster_words[:10])}...")
    
    def InterClusterDistance(self):
        dist = 0
        for i in range(self.k):
            dist +=np.sum(self.x[self.clusters == i] - self.centroids[i])**2
            dist = dist/len(self.x[self.clusters == i])
        return dist
# ------------------------------ UNCOMMENT FROM HERE LATER ------------------------------------------------------

# # Load and prepare data
# data = feather.read_feather(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\word-embeddings.feather')
# # x = data.iloc[:5,:].to_numpy()
# x = data.to_numpy()

# # Run K-means
# k = k_means(15)

# print("shape in k_means.py while passing",x.shape)

# k.fit(x)

# print(k.InterClusterDistance())

# import matplotlib.pyplot as plt

# # Determine the range of k values to test
# k_values = range(1, 100)
# inter_cluster_distances = []

# # Run K-means for each k and store the inter-cluster distances
# for k_val in k_values:
#   kmeans = k_means(k_val)
#   kmeans.fit(x)
#   inter_cluster_distances.append(kmeans.InterClusterDistance())

# # Plot the results
# plt.figure(figsize=(10, 6))
# plt.plot(k_values, inter_cluster_distances, marker='o')
# plt.title('K vs Inter-Cluster Distance')
# plt.xlabel('Number of Clusters (k)')
# plt.ylabel('Inter-Cluster Distance')
# plt.grid(True)
# plt.show()

# # # Print final centroids
# # print("\nFinal Centroids:")
# # for i, centroid in enumerate(k.centroids):
# #     print(f"Centroid {i}: {centroid[:5]}...")  # Print first 5 elements of each centroid