import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import seaborn as sns
# sys.path.append(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\models')
import models.knn.knn as a1

data = pd.read_csv(r'data\external\spotify.csv')
fig, axs = plt.subplots(5, 2, figsize=(20, 20))

# axs[0, 0].hist(data['explicit'].astype(np.uint), bins=2, edgecolor='black')

# # Plot distribution of explicit column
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

# # Plot distribution of energy column
axs[1, 1].hist(data['energy'], bins=20, edgecolor='black')
axs[1, 1].set_xlabel('Energy')
axs[1, 1].set_ylabel('Count')
axs[1, 1].set_title('Distribution of Energy')

axs[2,0].hist(data['duration_ms'], bins='auto', edgecolor='black')
axs[2,0].set_xlabel('Duration')
axs[2,0].set_ylabel('Count')
axs[2,0].set_title('Distribution of Duration')

axs[2,1].hist(data['acousticness'], bins='auto', edgecolor='black')
axs[2,1].set_xlabel('Acousticness')
axs[2,1].set_ylabel('Count')
axs[2,1].set_title('Distribution of Acousticness')

axs[3,0].hist(data['instrumentalness'], bins='auto', edgecolor='black')
axs[3,0].set_xlabel('Instrumentalness')
axs[3,0].set_ylabel('Count')
axs[3,0].set_title('Distribution of Instrumentalness')

axs[3,1].hist(data['liveness'], bins='auto', edgecolor='black')
axs[3,1].set_xlabel('Liveness')
axs[3,1].set_ylabel('Count')
axs[3,1].set_title('Distribution of Liveness')

axs[4,0].hist(data['loudness'], bins='auto', edgecolor='black')
axs[4,0].set_xlabel('Loudness')
axs[4,0].set_ylabel('Count')
axs[4,0].set_title('Distribution of Loudness')

plt.hist(data['speechiness'], bins='auto', edgecolor='black')
# plt.set_xlabel('Speechiness')
# plt.set_ylabel('Count')
# plt.set_title('Distribution of Speechiness')
plt.tight_layout()
plt.show()

# # Plot distribution of counts for a particular artist
# plt.figure(figsize=(20, 10))
# artist_counts = data['artists'].value_counts()
# plt.bar(artist_counts.index, artist_counts.values)
# axs[5, 0].set_xlabel('Artist')
# axs[5, 0].set_ylabel('Count')
# axs[5, 0].set_title('Distribution of Artist Counts')

# Adjust the layout to avoid overlapping

# plt.tight_layout()
# plt.violinplot(data['track_genre'], data['danceability'])
# plt.show()



plt.figure(figsize=(20, 10))
sns.violinplot(x='track_genre', y='danceability', data=data)
plt.xticks(rotation=90)
plt.title('Distribution of Danceability by Track Genre')
plt.tight_layout()
plt.show()

plt.figure(figsize=(20, 10))
sns.violinplot(x='track_genre', y='energy', data=data)
plt.xticks(rotation=90)
plt.title('Distribution of energy by Track Genre')
plt.tight_layout()
plt.show()


voilen_plots, vax = plt.subplots(4, 2, figsize=(20, 20))



sns.violinplot(x='track_genre', y='duration_ms', data=data, ax=vax[0, 0])
vax[0, 0].set_title('Distribution of Duration by Track Genre')
vax[0,0].set_xticklabels(vax[0,0].get_xticklabels(), rotation=90)

sns.violinplot(x='track_genre', y='acousticness', data=data, ax=vax[0, 1])
vax[0, 1].set_title('Distribution of Acousticness by Track Genre')
vax[0,1].set_xticklabels(vax[0,1].get_xticklabels(), rotation=90)

sns.violinplot(x='track_genre', y='instrumentalness', data=data, ax=vax[1, 0])
vax[1, 0].set_title('Distribution of Instrumentalness by Track Genre')
vax[1,0].set_xticklabels(vax[1,0].get_xticklabels(), rotation=90)

sns.violinplot(x='track_genre', y='liveness', data=data, ax=vax[1, 1])
vax[1, 1].set_title('Distribution of Liveness by Track Genre')
vax[1,1].set_xticklabels(vax[1,1].get_xticklabels(), rotation=90)

sns.violinplot(x='track_genre', y='loudness', data=data, ax=vax[2, 0])
vax[2, 0].set_title('Distribution of Loudness by Track Genre')
vax[2,0].set_xticklabels(vax[2,0].get_xticklabels(), rotation=90)

sns.violinplot(x='track_genre', y='speechiness', data=data, ax=vax[2, 1])
vax[2, 1].set_title('Distribution of Speechiness by Track Genre')
vax[2,1].set_xticklabels(vax[2,1].get_xticklabels(), rotation=90)

for _ in range(3):
    for __ in range(2):
        vax[_, __].tick_params(axis='both', labelsize=5)

plt.tight_layout()
plt.show()



