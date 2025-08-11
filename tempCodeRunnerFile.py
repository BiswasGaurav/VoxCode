import os
import numpy as np
import librosa
import zipfile
import glob
import random
import shutil
from sklearn.mixture import GaussianMixture
import librosa.display
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Rename for convenience
if os.path.exists("Data/recordings"):
    shutil.move("Data", "recordings")

# Function to extract MFCC features from audio file
def extract_features(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T  # Shape: (time_steps, n_mfcc)

# List of files
all_files = glob.glob("recordings/*.wav")
random.shuffle(all_files)

# -----------------------------
# Speaker Modeling
# -----------------------------
X = []
y = []

for file_path in all_files:
    filename = os.path.basename(file_path)
    speaker = filename.split('_')[1]
    features = extract_features(file_path)
    X.append(features)
    y.extend([speaker] * len(features))

X = np.vstack(X)
y = np.array(y)

unique_speakers = np.unique(y)
gmm_models = {}

for speaker in unique_speakers:
    speaker_features = X[y == speaker]
    gmm = GaussianMixture(n_components=8, covariance_type='diag', max_iter=200)
    gmm.fit(speaker_features)
    gmm_models[speaker] = gmm

def predict_speaker(mfcc_features, visualize=False):
    scores = {spkr: model.score(mfcc_features) for spkr, model in gmm_models.items()}
    if visualize:
        plt.figure(figsize=(8, 4))
        plt.bar(scores.keys(), scores.values(), color='skyblue')
        plt.title("GMM Log-Likelihood Scores for Speakers")
        plt.xlabel("Speaker")
        plt.ylabel("Score")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    return max(scores, key=scores.get)

# -----------------------------
# Digit Modeling
# -----------------------------
X_d = []
y_d = []

for file_path in all_files:
    filename = os.path.basename(file_path)
    digit = filename.split('_')[0]
    features = extract_features(file_path)
    X_d.append(features)
    y_d.extend([digit] * len(features))

X_d = np.vstack(X_d)
y_d = np.array(y_d)

digit_models = {}
unique_digits = np.unique(y_d)

for digit in unique_digits:
    digit_features = X_d[y_d == digit]
    gmm = GaussianMixture(n_components=8, covariance_type='diag', max_iter=200)
    gmm.fit(digit_features)
    digit_models[digit] = gmm

def predict_digit(mfcc_features, visualize=False):
    scores = {d: model.score(mfcc_features) for d, model in digit_models.items()}
    if visualize:
        plt.figure(figsize=(8, 4))
        plt.bar(scores.keys(), scores.values(), color='lightgreen')
        plt.title("GMM Log-Likelihood Scores for Digits")
        plt.xlabel("Digit")
        plt.ylabel("Score")
        plt.tight_layout()
        plt.show()
    return max(scores, key=scores.get)

# -----------------------------
# Visualization Function
# -----------------------------
def visualize_sample(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    librosa.display.waveshow(y, sr=sr)
    plt.title("Waveform")

    plt.subplot(1, 2, 2)
    librosa.display.specshow(mfcc, x_axis='time', sr=sr)
    plt.title("MFCC")
    plt.colorbar()

    plt.tight_layout()
    plt.show()

print("\n=== Combined Speaker + Digit Recognition ===\n")

test_files = all_files[:10]
correct_speaker = 0
correct_digit = 0

for idx, file in enumerate(test_files, 1):
    filename = os.path.basename(file)
    true_digit = filename.split('_')[0]
    true_speaker = filename.split('_')[1]
    mfcc = extract_features(file)

    print(f"Test {idx}: {filename}")

    # Only visualize waveform & MFCC for the first sample
    if idx == 1:
        visualize_sample(file)

    pred_digit = predict_digit(mfcc)
    pred_speaker = predict_speaker(mfcc)

    digit_correct = pred_digit == true_digit
    speaker_correct = pred_speaker == true_speaker
    correct_digit += digit_correct
    correct_speaker += speaker_correct

    # Visualize bar plots only for incorrect predictions
    if not digit_correct:
        print("Digit misclassified. Showing prediction scores:")
        predict_digit(mfcc, visualize=True)

    if not speaker_correct:
        print("Speaker misclassified. Showing prediction scores:")
        predict_speaker(mfcc, visualize=True)

    print(f"True Label:     {true_digit}-{true_speaker}")
    print(f"Predicted:      {pred_digit}-{pred_speaker}")
    print(f"Digit Correct:  {'✅' if digit_correct else '❌'}")
    print(f"Speaker Correct:{'✅' if speaker_correct else '❌'}")
    print("-" * 50)

# Final accuracy
print("\n=== Final Accuracy ===")
print(f"Digit Accuracy:  {correct_digit} / {len(test_files)}")
print(f"Speaker Accuracy:{correct_speaker} / {len(test_files)}")

# Visualize intensity over time (RMS Energy)
def plot_intensity(file_path):
    y, sr = librosa.load(file_path, sr=None)
    rms = librosa.feature.rms(y=y)[0]
    frames = range(len(rms))
    times = librosa.frames_to_time(frames, sr=sr)

    plt.figure(figsize=(12, 4))
    plt.plot(times, rms, color='purple', linewidth=2)
    plt.title("Voice Intensity Over Time (RMS Energy)")
    plt.xlabel("Time (s)")
    plt.ylabel("Intensity")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Example: analyze a single file
sample_file = "recordings/1_george_1.wav"
print(f"\nAnalyzing intensity for: {sample_file}")
plot_intensity(sample_file)