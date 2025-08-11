import os
import numpy as np
import librosa
import glob
import random
from sklearn.mixture import GaussianMixture
import joblib
from sklearn.metrics import accuracy_score

RECORDINGS_PATH = "recordings"
N_MFCC = 13
N_COMPONENTS = 8
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    return mfcc.T

all_files = glob.glob(f"{RECORDINGS_PATH}/*.wav")
if len(all_files) == 0:
    raise FileNotFoundError(f"No WAV files found in {RECORDINGS_PATH}")
random.shuffle(all_files)

# Split files: 80% train, 20% test
split_idx = int(0.8 * len(all_files))
train_files = all_files[:split_idx]
test_files = all_files[split_idx:]

# -------- SPEAKER MODEL TRAINING -------- #
X_speaker = []
y_speaker = []

for file_path in train_files:
    filename = os.path.basename(file_path)
    speaker = filename.split("_")[1]
    features = extract_features(file_path)
    X_speaker.append(features)
    y_speaker.extend([speaker] * len(features))

X_speaker = np.vstack(X_speaker)
y_speaker = np.array(y_speaker)
unique_speakers = np.unique(y_speaker)

speaker_models = {}
print("Training speaker models...")
for speaker in unique_speakers:
    features = X_speaker[y_speaker == speaker]
    model = GaussianMixture(n_components=N_COMPONENTS, covariance_type='diag', max_iter=200)
    model.fit(features)
    speaker_models[speaker] = model

joblib.dump(speaker_models, os.path.join(MODEL_DIR, "speaker_models.pkl"))

# -------- DIGIT MODEL TRAINING -------- #
X_digit = []
y_digit = []

for file_path in train_files:
    filename = os.path.basename(file_path)
    digit = filename.split("_")[0]
    features = extract_features(file_path)
    X_digit.append(features)
    y_digit.extend([digit] * len(features))

X_digit = np.vstack(X_digit)
y_digit = np.array(y_digit)
unique_digits = np.unique(y_digit)

digit_models = {}
print("Training digit models...")
for digit in unique_digits:
    features = X_digit[y_digit == digit]
    model = GaussianMixture(n_components=N_COMPONENTS, covariance_type='diag', max_iter=200)
    model.fit(features)
    digit_models[digit] = model

joblib.dump(digit_models, os.path.join(MODEL_DIR, "digit_models.pkl"))
print("Models trained and saved in 'models/' folder.")

# -------- SPEAKER MODEL EVALUATION -------- #
true_speakers = []
predicted_speakers = []

for file_path in test_files:
    filename = os.path.basename(file_path)
    true_speaker = filename.split("_")[1]
    features = extract_features(file_path)

    scores = {spk: model.score(features) for spk, model in speaker_models.items()}
    predicted_speaker = max(scores, key=scores.get)

    true_speakers.append(true_speaker)
    predicted_speakers.append(predicted_speaker)

speaker_accuracy = accuracy_score(true_speakers, predicted_speakers)
print(f"Speaker Recognition Accuracy: {speaker_accuracy * 100:.2f}%")

# -------- DIGIT MODEL EVALUATION -------- #
true_digits = []
predicted_digits = []

for file_path in test_files:
    filename = os.path.basename(file_path)
    true_digit = filename.split("_")[0]
    features = extract_features(file_path)

    scores = {d: model.score(features) for d, model in digit_models.items()}
    predicted_digit = max(scores, key=scores.get)

    true_digits.append(true_digit)
    predicted_digits.append(predicted_digit)

digit_accuracy = accuracy_score(true_digits, predicted_digits)
print(f"Digit Recognition Accuracy: {digit_accuracy * 100:.2f}%")
