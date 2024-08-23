import models.knn.knn as a1
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv(r'data\external\spotify.csv')
fig, axs = plt.subplots(5, 2, figsize=(20, 20))

X = data[['danceability', 'energy']]
y = data['track_genre']
y = list(y)
X = np.array(X)
# print(type(X))
# print(type(y))



KNN = a1.KNN(3)
KNN.fit(X, y)
# print(X[1].shape)
print(KNN.predict(X[1])) 



# X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
# y = np.array([1, 1, 3, 4, 5])

# KNN.fit(X, y)
# print(KNN.predict(np.array([5,5]))) #