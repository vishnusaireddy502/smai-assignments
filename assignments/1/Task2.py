import models.knn.knn as a1
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv(r'data\external\spotify.csv')
columns_to_check = [col for col in data.columns if col != 'track_genre']
data_without_duplicates = data.drop_duplicates(subset=columns_to_check, keep='first')
# data = data.drop_duplicates

test_data = pd.read_csv(r'data\external\spotify-2\test.csv')
train_data = pd.read_csv(r'data\external\spotify-2\train.csv')
val_data = pd.read_csv(r'data\external\spotify-2\validate.csv')
print('data loaded')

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
best_accuracy = 0
best_k = 0
y_pred = []
count = 0
for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1
print(count)
print(f'Accuracy: {count/len(y_pred)} for k = 1')
if count/len(y_pred) > best_accuracy:
    best_accuracy = count/len(y_pred)
    best_k = 1

KNN = a1.KNN(3, 3)
KNN.fit(X_train, y_train)

# Predict the genre of the first 10 songs in the ṇtest set
y_pred = []
count = 0
TP = 0
TN = 0
FP = 0
FN = 0
for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')

    if y_pred[i] == y_test[i]:
        count += 1
        TP += 1
    else:
        FP += 1
        FN += 1

      
print('Accuracy:', count/len(y_pred), 'for k = 3')

if count/len(y_pred) > best_accuracy:
    best_accuracy = count/len(y_pred)
    best_k = 3

KNN = a1.KNN(5, 3)
KNN.fit(X_train, y_train)

# Predict the genre of the first 10 songs in the ṇtest set
y_pred = []
count = 0
for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1
print('Accuracy:', count/len(y_pred), 'for k = 5')

if count/len(y_pred) > best_accuracy:
    best_accuracy = count/len(y_pred)
    best_k = 5

best_distance = 0

KNN = a1.KNN(best_k, 1)
KNN.fit(X_train, y_train)

# Predict the genre of the first 10 songs in the ṇtest set
y_pred = []
count = 0
for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1
print('Accuracy:', count/len(y_pred), f'for k = {best_k}', f'and distance = 1')

if count/len(y_pred) > best_accuracy:
    best_accuracy = count/len(y_pred)
    best_distance = 1

KNN = a1.KNN(best_k, 2)
KNN.fit(X_train, y_train)

# Predict the genre of the first 10 songs in the ṇtest set
y_pred = []
count = 0
for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1
print('Accuracy:', count/len(y_pred), f'for k = {best_k}', f'and distance = 2')

if count/len(y_pred) > best_accuracy:
    best_accuracy = count/len(y_pred)
    best_distance = 2

KNN = a1.KNN(best_k, 3)
KNN.fit(X_train, y_train)

# Predict the genre of the first 10 songs in the ṇtest set
y_pred = []
count = 0

for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1
print('Accuracy:', count/len(y_pred), f'for k = {best_k}', f'and distance = 3')

if count/len(y_pred) > best_accuracy:
    best_accuracy = count/len(y_pred)
    best_distance = 3

print(f'Best accuracy: {best_accuracy} for k = {best_k} and distance = {best_distance}')






X_val = val_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y_val = val_data['track_genre']

X = train_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y = train_data['track_genre']

X_test = test_data[['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']]
y_test = test_data['track_genre']

KNN = a1.KNN(best_k, best_distance)
KNN.fit(X, y)

# Predict the genre of the first 10 songs in the ṇtest set

y_pred = []
count = 0
for i in range(len(val_data)):
    y_pred.append(KNN.predict(X_val.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_val[i]:
        count += 1
print('Accuracy on Validation:', count/len(y_pred), f'for k = {best_k}')

y_pred = []
count = 0

for i in range(len(X_test)):
    y_pred.append(KNN.predict(X_test.iloc[i]))
    # print(f'Predicted genre: {y_pred[i]}')
    # print(f'Actual genre: {y_train[i]}')
    if y_pred[i] == y_test[i]:
        count += 1  
print('Accuracy on test:', count/len(y_pred), f'for k = {best_k}')




k_values = [1, 3, 5]
accuracy_values = []

for k in k_values:
    KNN = a1.KNN(k, best_distance)
    KNN.fit(X_train, y_train)

    y_pred = []
    count = 0
    for i in range(len(X_test)):
        y_pred.append(KNN.predict(X_test.iloc[i]))
        if y_pred[i] == y_test[i]:
            count += 1
    accuracy = count / len(y_pred)
    accuracy_values.append(accuracy)

plt.plot(k_values, accuracy_values)
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy on Test Data')
plt.show()


