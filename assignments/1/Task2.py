import models.knn.knn as a1
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv(r'data\external\spotify.csv')

X = data[['danceability', 'energy']]
y = data['track_genre']

KNN = a1.KNN(3, 3)
KNN.fit(X, y)
# print(X.iloc[1])
print(KNN.predict(X.iloc[1])) 
print(KNN.predict(data[['track_genre']].iloc[1]))