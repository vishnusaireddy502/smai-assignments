# from collections import Counter
# import numpy as np

# class KNN:
#     def __init__(self, k, p):
#         self.p = p
#         self.k = k
    
#     def fit(self, X, y):
#         self.X = X
#         self.y = y

#     def predict(self, x_pred):
#         y_pred = []
#         result = self.X - x_pred
#         result = np.sum(result**self.p, axis=1)
        
#         result = result**(1/self.p)

#         result = result.tolist()
#         result_sorted = sorted(result)
#         # print(len(result_sorted))
#         # print(self.y[len(result_sorted)-1])

#         for i in range(self.k):
#             index = result.index(result_sorted[i])
        
#             # print('k:', i)
#             # print('index:', self.y[index])
#             y_pred.append(self.y[index])
#         y_pred = Counter(y_pred)

#         max = -100000

#         for key, value in y_pred.items():
#             if value > max:
#                 max = value
#                 y_pred = key
#         return y_pred

#     # def predict(self, x_pred):
#     #     distances = np.sum((self.X - x_pred)**self.p, axis=1)**(1/self.p)
        
#     #     # Get indices of k nearest neighbors, ignoring NaN values
#     #     nearest_neighbor_ids = np.argsort(distances)
#     #     nearest_neighbor_ids = nearest_neighbor_ids[~np.isnan(distances[nearest_neighbor_ids])][:self.k]
        
#     #     # Get the labels of the k nearest neighbors
#     #     k_nearest_labels = [self.y.iloc[i] for i in nearest_neighbor_ids]
        
#     #     # Count occurrences of each label
#     #     most_common = Counter(k_nearest_labels).most_common(1)
        
#     #     # Return the most common label
#     #     return most_common[0][0] if most_common else None


from collections import Counter
import numpy as np

class KNN:
    def __init__(self, k, p):
        self.k = k
        self.p = p
    
    def fit(self, X, y):
        self.X = X
        self.y = y

    def predict(self, x_pred):
        # Calculate the Minkowski distance
        distances = np.sum(np.abs(self.X - x_pred)**self.p, axis=1)**(1/self.p)
        
        # Get indices of k nearest neighbors
        nearest_neighbor_ids = np.argsort(distances)[:self.k]
        
        # Get the labels of the k nearest neighbors
        k_nearest_labels = [self.y[i] for i in nearest_neighbor_ids]
        
        # Count occurrences of each label
        most_common = Counter(k_nearest_labels).most_common(1)
        
        # Return the most common label
        return most_common[0][0] if most_common else None
