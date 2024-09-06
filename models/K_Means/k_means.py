import numpy as np
import pyarrow.feather as feather


class k_means:
    def __init__(self, k):
        self.k = k
        self.centroids = None
        self.clusters = None
    def fit(self, x):
        shape = list(x.shape)
        shape = shape.insert(0, self.k)

        self.means = np.random.randint(0, x.shape[0], size = self.k)
        # to ensure unique values of means
        while len(np.unique(self.means)) < len(self.means):
          self.means = np.random.randint(0, x.shape[0], size = self.k)
        self.x = x

        self.centroids = x[self.means]
        print(self.centroids[0][0], self.centroids[1][0])



k = k_means(2)
x = feather.read_feather(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\word-embeddings.feather')
x = x.iloc[:5,:]
x = x.to_numpy()
 
k.fit(x)




