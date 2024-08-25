import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
from time import time
from models.knn.knn import KNN # Adjust this import based on your file structure

def measure_prediction_time(clf, X_test):
    start_time = time()
    if isinstance(clf, KNN):
        # Predict one by one for custom KNN
        for x in range(len(X_test)):
            clf.predict(X_test.iloc[x])
    else:
        # Use bulk prediction for sklearn KNN
        clf.predict(X_test)
    end_time = time()
    return end_time - start_time

# List of k values to test
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
p = 2  # Euclidean distance

sklearn_times = []
custom_times = []

# Load data
test_data = pd.read_csv(r'data\external\spotify-2\test.csv')
train_data = pd.read_csv(r'data\external\spotify-2\train.csv')

print('Data loaded')

X_train = train_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y_train = train_data['track_genre']

X_test = test_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y_test = test_data['track_genre']

for k in k_values:
    print(f"Testing for k={k}")
    
    # Scikit-learn KNN
    sklearn_knn = KNeighborsClassifier(n_neighbors=k, p=p)
    sklearn_knn.fit(X_train, y_train)
    sklearn_time = measure_prediction_time(sklearn_knn, X_test)
    sklearn_times.append(sklearn_time)

    # Your custom KNN
    custom_knn = KNN(k=k, p=p)
    custom_knn.fit(X_train, y_train)
    custom_time = measure_prediction_time(custom_knn, X_test)
    custom_times.append(custom_time)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(k_values, sklearn_times, marker='o', label='Scikit-learn KNN')
plt.plot(k_values, custom_times, marker='s', label='Custom KNN')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Prediction Time (seconds)')
plt.title('KNN Prediction Time Comparison')
plt.legend()
plt.grid(True)
plt.show()

# Print the times for each k
for k, sklearn_t, custom_t in zip(k_values, sklearn_times, custom_times):
    print(f"k={k}: Scikit-learn={sklearn_t:.4f}s, Custom={custom_t:.4f}s")