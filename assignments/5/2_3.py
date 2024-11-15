
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.mixture import GaussianMixture
cwd = os.getcwd()
main_dir = os.path.join(cwd)
main_dir = os.path.abspath(main_dir)
import sys
sys.path.append(os.path.join(main_dir))
# from models import KDE
import models.KDE.kde as KDE


def generate_circle_data(num_points, radius, noise_level=0.1):
    angles = np.random.uniform(0, 2 * np.pi, num_points)
    radii = radius * np.sqrt(np.random.uniform(0, 1, num_points))
    x = radii * np.cos(angles) + np.random.normal(0, noise_level, num_points)
    y = radii * np.sin(angles) + np.random.normal(0, noise_level, num_points)
    return np.vstack((x, y)).T

large_circle_data = generate_circle_data(3000, 2, 0.1)
small_circle_data = generate_circle_data(500, 0.25, 0.1)
small_circle_data += 1
data = np.vstack((large_circle_data, small_circle_data))

# Fit KDE
kde = KDE.KDE(kernel='gaussian', bandwidth=0.5)
kde.fit(data)

# Visualize KDE density estimate
print("KDE Density Estimation")
kde.visualize(-6, 6, -6, 6)

# Fit GMM with different number of components
print("GMM with 2 components")
gmm_2 = GaussianMixture(n_components=2, covariance_type='full').fit(data)
labels_2 = gmm_2.predict(data)

print("GMM with 5 components")
gmm_5 = GaussianMixture(n_components=5, covariance_type='full').fit(data)
labels_5 = gmm_5.predict(data)

# Visualize GMM clustering with 2 components
plt.figure(figsize=(8, 8))
plt.scatter(data[:, 0], data[:, 1], c=labels_2, cmap='viridis', s=5)
plt.title("GMM Clustering with 2 Components")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.colorbar()
plt.show()

# Visualize GMM clustering with 5 components
plt.figure(figsize=(8, 8))
plt.scatter(data[:, 0], data[:, 1], c=labels_5, cmap='viridis', s=5)
plt.title("GMM Clustering with 5 Components")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.colorbar()
plt.show()