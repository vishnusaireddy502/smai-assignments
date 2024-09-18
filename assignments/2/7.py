from models.K_Means.k_means import k_means
import numpy as np
import pyarrow.feather as feather

data = feather.read_feather(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\word-embeddings.feather')
# x = data.iloc[:5,:].to_numpy()
x = data.to_numpy()

# Fit K-means with k=9
k_9 = k_means(9)
k_9.fit(x)

# Assign each word to a cluster
clusters = k_9.print_clusters()

