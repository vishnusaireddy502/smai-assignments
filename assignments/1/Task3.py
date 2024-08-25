import models.knn.knn as a1
import numpy as np
import pandas as pd

# Load the data
data = pd.read_csv(r'data\external\spotify.csv')
columns_to_check = [col for col in data.columns if col != 'track_genre']
data_without_duplicates = data.drop_duplicates(subset=columns_to_check, keep='first')

test_data = pd.read_csv(r'data\external\spotify-2\test.csv')
train_data = pd.read_csv(r'data\external\spotify-2\train.csv')
val_data = pd.read_csv(r'data\external\spotify-2\validate.csv')
print('data loaded')

# Feature and target separation
X = data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y = data['track_genre']

# Split the data into training and testing
training_idx, test_idx = np.random.permutation(X.shape[0])[:int(X.shape[0]*0.8)], np.random.permutation(X.shape[0])[int(X.shape[0]*0.8):]
X_train, X_test, y_train, y_test = X.iloc[training_idx], X.iloc[test_idx], y.iloc[training_idx], y.iloc[test_idx]

X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

# Initialize the FastKNN class
FastKNN = a1.FastKNN(1, 3)
FastKNN.fit(X_train, y_train)

# Hyperparameter tuning for best k and distance
best_accuracy = 0
best_k = 0
best_distance = 0

for k in [1, 3, 5]:
    for p in [1, 2, 3]:
        FastKNN = a1.FastKNN(k, p)
        FastKNN.fit(X_train, y_train)
        
        y_pred = FastKNN.predict(X_test)
        accuracy = np.mean(y_pred == y_test)
        
        print(f'Accuracy: {accuracy} for k = {k} and distance = {p}')
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = k
            best_distance = p

print(f'Best accuracy: {best_accuracy} for k = {best_k} and distance = {best_distance}')

# Validation and testing with the best hyperparameters
X_val = val_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y_val = val_data['track_genre']

X = train_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y = train_data['track_genre']

X_test = test_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y_test = test_data['track_genre']

FastKNN = a1.FastKNN(best_k, best_distance)
FastKNN.fit(X, y)

# Validate
y_pred = FastKNN.predict(X_val)
accuracy_val = np.mean(y_pred == y_val)
print('Accuracy on Validation:', accuracy_val, f'for k = {best_k}')

# Test
y_pred = FastKNN.predict(X_test)
accuracy_test = np.mean(y_pred == y_test)
print('Accuracy on test:', accuracy_test, f'for k = {best_k}')

import matplotlib.pyplot as plt

k_values = [1, 3, 5]
accuracy_values = []

for k in k_values:
    FastKNN = a1.FastKNN(k, best_distance)
    FastKNN.fit(X_train, y_train)
    
    y_pred = FastKNN.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    
    accuracy_values.append(accuracy)

plt.plot(k_values, accuracy_values)
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.title('Accuracy vs k')
plt.show()