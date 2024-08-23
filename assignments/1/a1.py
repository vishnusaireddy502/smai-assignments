import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
data = pd.read_csv(r'data\external\spotify.csv')
fig, axs = plt.subplots(5, 2, figsize=(12, 10))

# Plot distribution of explicit column
axs[0, 0].hist(data['explicit'].astype(np.uint), bins=2, edgecolor='black')
axs[0, 0].set_xticks([0, 1])
axs[0, 0].set_xlabel('Explicit')
axs[0, 0].set_ylabel('Count')
axs[0, 0].set_title('Distribution of Explicit')

# Plot distribution of track_popularity column
axs[0, 1].hist(data['popularity'], bins=20, edgecolor='black')
axs[0, 1].set_xlabel('Track Popularity')
axs[0, 1].set_ylabel('Count')
axs[0, 1].set_title('Distribution of Track Popularity')

# Plot distribution of danceability column
axs[1, 0].hist(data['danceability'], bins=20, edgecolor='black')
axs[1, 0].set_xlabel('Danceability')
axs[1, 0].set_ylabel('Count')
axs[1, 0].set_title('Distribution of Danceability')

# Plot distribution of energy column
axs[1, 1].hist(data['energy'], bins=20, edgecolor='black')
axs[1, 1].set_xlabel('Energy')
axs[1, 1].set_ylabel('Count')
axs[1, 1].set_title('Distribution of Energy')

axs[2,0].hist(data['duration_ms'], bins='auto', edgecolor='black')
axs[2,0].set_xlabel('Duration')
axs[2,0].set_ylabel('Count')
axs[2,0].set_title('Distribution of Duration')

# Plot distribution of counts for a particular artist
# artist_counts = data['artists'].value_counts()
# axs[2, 0].bar(artist_counts.index, artist_counts.values)
# axs[2, 0].set_xlabel('Artist')
# axs[2, 0].set_ylabel('Count')
# axs[2, 0].set_title('Distribution of Artist Counts')

# Adjust the layout to avoid overlapping
plt.tight_layout()
plt.show()