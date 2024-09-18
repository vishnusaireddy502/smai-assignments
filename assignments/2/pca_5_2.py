from models.PCA.pca import PCA
import numpy as np
import pyarrow.feather as feather
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load data
data = feather.read_feather('data/external/word-embeddings.feather')
words = data.iloc[:, 0].values
X = np.stack(data.iloc[:, 1].values)  # Convert the embeddings to a numpy array

# Perform PCA for 2D
pca_2 = PCA(n_components=2)
pca_2.fit(X)
X_pca_2 = pca_2.transform(X)
print(X_pca_2.shape)
# Check if PCA worked correctly
print("PCA for 2 dim check result:", pca_2.checkPCA(X))

# Perform PCA for 3D
pca_3 = PCA(n_components=3)
pca_3.fit(X)
X_pca_3 = pca_3.transform(X)
print(X_pca_3.shape)
# Check if PCA worked correctly
print("PCA for 3 dim check result:", pca_3.checkPCA(X))

# Visualize 2D PCA
plt.figure(figsize=(10, 8))
plt.scatter(X_pca_2[:, 0], X_pca_2[:, 1], c='blue', marker='o')
plt.title('2D PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid()
# Annotate 2D PCA points with words
for i, word in enumerate(words):
    plt.annotate(word, (X_pca_2[i, 0], X_pca_2[i, 1]), fontsize=8)
plt.show()

# Visualize 3D PCA
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(X_pca_3[:, 0], X_pca_3[:, 1], X_pca_3[:, 2], c='red', marker='^')
ax.set_title('3D PCA')
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.set_zlabel('Principal Component 3')
# Annotate 3D PCA points with words
for i, word in enumerate(words):
    ax.text(X_pca_3[i, 0], X_pca_3[i, 1], X_pca_3[i, 2], word, fontsize=8)
plt.show()

