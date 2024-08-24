import models.knn.knn as a1
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv(r'data\external\spotify.csv')
columns_to_check = [col for col in data.columns if col != 'track_genre']
data_without_duplicates = data.drop_duplicates(subset=columns_to_check, keep='first')
# data = data.drop_duplicates

X = data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y = data['track_genre']

training_idx, test_idx = np.random.permutation(X.shape[0])[:int(X.shape[0]*0.8)], np.random.permutation(X.shape[0])[int(X.shape[0]*0.8):]
X_train, X_test, y_train, y_test = X.iloc[training_idx], X.iloc[test_idx], y.iloc[training_idx], y.iloc[test_idx]



X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)

X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

KNN = a1.KNN(1, 3)
KNN.fit(X_train, y_train)

# print(KNN.predict(X_train.iloc[1]))
# print(y_train[1])

# Predict the genre of the first 10 songs in the ṇtest set
y_pred = []
count = 0
for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1
print(count)
print(f'Accuracy: {count/len(y_pred)}')


