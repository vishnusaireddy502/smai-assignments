
import numpy as np
import matplotlib.pyplot as plt
import os

cwd = os.getcwd()
main_dir = os.path.join(cwd)
main_dir = os.path.abspath(main_dir)
import sys
sys.path.append(os.path.join(main_dir))
from models import KDE


def generate_circle_data(num_points, radius, noise_level=0.1):
    """
    Generate points within a circle with a given radius and noise level.
    """
    angles = np.random.uniform(0, 2 * np.pi, num_points)
    radii = radius * np.sqrt(np.random.uniform(0, 1, num_points))
    # x = radii * np.cos(angles) + np.random.normal(0, noise_level, num_points)
    # y = radii * np.sin(angles) + np.random.normal(0, noise_level, num_points)
    x = radii * np.cos(angles) 
    y = radii * np.sin(angles) 
    return np.vstack((x, y)).T

# Parameters for the circles
large_circle_radius = 2
small_circle_radius = 0.25
large_circle_points = 3000
small_circle_points = 500
noise_level_large = 0.1
noise_level_small = 0.1

# Generate the data
large_circle_data = generate_circle_data(large_circle_points, large_circle_radius, noise_level_large)
small_circle_data = generate_circle_data(small_circle_points, small_circle_radius, noise_level_small)
small_circle_data+= 1


# Plotting the synthetic dataset
plt.figure(figsize=(8, 8))
plt.scatter(large_circle_data[:, 0], large_circle_data[:, 1], color='blue', alpha=0.4, s=5, label='Large Circle')
plt.scatter(small_circle_data[:, 0], small_circle_data[:, 1], color='red', alpha=0.6, s=5, label='Small Circle')
plt.title("Synthetic Dataset with Two Overlapping Circles")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.grid(True)
plt.legend()
plt.show()

