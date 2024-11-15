import os
import glob
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def extract_mfcc(file_path, n_mfcc=13):
    """
    Extract MFCC features from an audio file.
    Args:
        file_path (str): Path to the audio file.
        n_mfcc (int): Number of MFCCs to extract.
    Returns:
        np.ndarray: MFCC features.
    """
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc

def visualize_mfcc(mfcc, title="MFCC", path=None):
    """
    Visualize the MFCC features as a heatmap.
    Args:
        mfcc (np.ndarray): MFCC features.
        title (str): Title of the plot.
    """
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc, x_axis='time')
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("MFCC Coefficients")
    plt.tight_layout()

    if path:
        plt.savefig(path)
    plt.show()

# Load and visualize MFCC features for a sample audio file
# Replace 'dataset_directory' with the path to your FSDD dataset directory
dataset_directory = r"C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\FSDD\recordings"
audio_files = glob.glob(os.path.join(dataset_directory, "*.wav"))

# Process a sample file
sample_file = audio_files[0]  # Change index to visualize other samples if needed
mfcc = extract_mfcc(sample_file)
visualize_mfcc(mfcc, title=f"MFCC of {os.path.basename(sample_file)}")

# Process and visualize MFCC for each digit (optional)
for digit in range(10):
    digit_files = [f for f in audio_files if f'{digit}_' in f]
    if digit_files:
        mfcc = extract_mfcc(digit_files[0])  # Process the first file for each digit
        # Path = f"assignments\5\figures\3\mfcc_digit_{digit}.png"

        visualize_mfcc(mfcc, title=f"MFCC of Digit {digit}", path=f"assignments\\5\\figures\\3\mfcc_digit_{digit}.png")
    print(digit)
