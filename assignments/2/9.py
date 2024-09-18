
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from models.PCA.pca import PCA
from models.knn.knn import KNN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import time

def calculate_metrics(y_true, y_pred):
    return {
        'f1_score': f1_score(y_true, y_pred, average='weighted'),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted')
    }

def predict_sample_by_sample(model, X):
    predictions = []
    for _, sample in X.iterrows():
        predictions.append(model.predict(sample.values.reshape(1, -1)))
    return np.array(predictions)

# Load the Spotify dataset
data = pd.read_csv('data/external/spotify.csv')

# Prepare the features and target
X = data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y = data['track_genre']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reset indices to ensure consistency
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# Generate scree plot
pca = PCA(n_components=X_train_scaled.shape[1])
pca.fit(X_train_scaled.values)

explained_variance_ratio = np.cumsum(pca.components**2)
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio)
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.title('Scree Plot')
plt.show()

# Determine optimal number of components (e.g., 95% explained variance)
optimal_components = np.argmax(explained_variance_ratio >= 0.95) + 1

# Apply PCA with optimal number of components
pca_optimal = PCA(n_components=optimal_components)
pca_optimal.fit(X_train_scaled.values)
X_train_pca = pd.DataFrame(pca_optimal.transform(X_train_scaled.values))
X_test_pca = pd.DataFrame(pca_optimal.transform(X_test_scaled.values))

# Use the best k and distance
best_k = 1
best_p = 1

# Train KNN on full dataset
knn_full = KNN(best_k, best_p)
start_time = time.time()
knn_full.fit(X_train_scaled, y_train)
y_pred_full = predict_sample_by_sample(knn_full, X_test_scaled)
inference_time_full = time.time() - start_time

# Train KNN on reduced dataset
knn_pca = KNN(best_k, best_p)
start_time = time.time()
knn_pca.fit(X_train_pca, y_train)
y_pred_pca = predict_sample_by_sample(knn_pca, X_test_pca)
inference_time_pca = time.time() - start_time

# Calculate metrics
metrics_full = calculate_metrics(y_test, y_pred_full)
metrics_pca = calculate_metrics(y_test, y_pred_pca)

# Print results
print(f"Optimal number of PCA components: {optimal_components}")
print("\nMetrics for full dataset:")
print(metrics_full)
print(f"Inference time: {inference_time_full:.4f} seconds")

print("\nMetrics for PCA-reduced dataset:")
print(metrics_pca)
print(f"Inference time: {inference_time_pca:.4f} seconds")

# Plot inference times
plt.figure(figsize=(10, 6))
plt.bar(['Full Dataset', 'PCA-reduced Dataset'], [inference_time_full, inference_time_pca])
plt.ylabel('Inference Time (seconds)')
plt.title('Inference Time Comparison')
plt.show()

# Plot accuracy vs k (for demonstration, we'll use k values 1, 3, 5)
k_values = [1, 3, 5]
accuracy_values_full = []
accuracy_values_pca = []

for k in k_values:
    knn_full = KNN(k, best_p)
    knn_full.fit(X_train_scaled, y_train)
    y_pred_full = predict_sample_by_sample(knn_full, X_test_scaled)
    accuracy_full = accuracy_score(y_test, y_pred_full)
    accuracy_values_full.append(accuracy_full)

    knn_pca = KNN(k, best_p)
    knn_pca.fit(X_train_pca, y_train)
    y_pred_pca = predict_sample_by_sample(knn_pca, X_test_pca)
    accuracy_pca = accuracy_score(y_test, y_pred_pca)
    accuracy_values_pca.append(accuracy_pca)

plt.figure(figsize=(10, 6))
plt.plot(k_values, accuracy_values_full, label='Full Dataset')
plt.plot(k_values, accuracy_values_pca, label='PCA-reduced Dataset')
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.title('Accuracy vs k')
plt.legend()
plt.show()

# Print improvement or degradation in metrics
for metric in metrics_full.keys():
    diff = metrics_pca[metric] - metrics_full[metric]
    if diff > 0:
        print(f"{metric} improved by {diff:.4f} with PCA")
    elif diff < 0:
        print(f"{metric} degraded by {abs(diff):.4f} with PCA")
    else:
        print(f"{metric} remained the same with PCA")

# Print improvement in inference time
time_diff = inference_time_full - inference_time_pca
if time_diff > 0:
    print(f"Inference time improved by {time_diff:.4f} seconds with PCA")
elif time_diff < 0:
    print(f"Inference time degraded by {abs(time_diff):.4f} seconds with PCA")
else:
    print("Inference time remained the same with PCA")