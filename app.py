import streamlit as st
import librosa
import numpy as np
import joblib
import matplotlib.pyplot as plt
import librosa.display
from PIL import Image

@st.cache_resource
def load_models():
    speaker_models = joblib.load("models/speaker_models.pkl")
    digit_models = joblib.load("models/digit_models.pkl")
    return speaker_models, digit_models

def extract_features(file, n_mfcc=13):
    y, sr = librosa.load(file, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return y, sr, mfcc.T

def predict_with_scores(mfcc, speaker_models, digit_models):
    speaker_scores = {spkr: model.score(mfcc) for spkr, model in speaker_models.items()}
    digit_scores = {digit: model.score(mfcc) for digit, model in digit_models.items()}
    return (max(digit_scores, key=digit_scores.get), digit_scores,
            max(speaker_scores, key=speaker_scores.get), speaker_scores)

def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Waveform")
    return fig

def plot_mfcc(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=ax)
    ax.set_title("MFCC")
    fig.colorbar(img, ax=ax)
    return fig

def plot_intensity(y, sr):
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, rms, color='purple')
    ax.set_title("RMS Energy (Intensity)")
    return fig

def plot_mel_spectrogram(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax)
    ax.set_title("Mel Spectrogram (dB)")
    fig.colorbar(img, ax=ax, format="%+2.f dB")
    return fig

def plot_pitch(y, sr):
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    times = librosa.times_like(f0)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, f0, color='green')
    ax.set_title("Pitch Contour")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    return fig

def plot_zero_crossing(y, sr):
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    times = librosa.frames_to_time(np.arange(len(zcr)), sr=sr)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, zcr, color='orange')
    ax.set_title("Zero Crossing Rate")
    return fig

def plot_bar_chart(scores, title, xlabel="Model", ylabel="Score"):
    fig, ax = plt.subplots(figsize=(8, 4))
    items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*items)
    ax.bar(labels, values, color='steelblue')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

st.set_page_config(page_title="Speaker and Digit Recognition", layout="wide")
st.title("Speaker and Digit Recognition System")
st.write("Upload a spoken digit `.wav` file to analyze audio features and classify the speaker and spoken digit.")
audio_file = st.file_uploader("Upload a WAV audio file", type=["wav"])
if audio_file is not None:
    st.audio(audio_file)
    y, sr, mfcc = extract_features(audio_file)
    speaker_models, digit_models = load_models()
    pred_digit, digit_scores, pred_speaker, speaker_scores = predict_with_scores(mfcc, speaker_models, digit_models)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Digit Classification")
        st.write(f"**Predicted Digit:** `{pred_digit}`")
        st.pyplot(plot_bar_chart(digit_scores, "Digit Classification Scores"))
    with col2:
        st.subheader("Speaker Classification")
        st.write(f"**Predicted Speaker:** `{pred_speaker}`")
        st.pyplot(plot_bar_chart(speaker_scores, "Speaker Classification Scores"))
    st.subheader("Audio Feature Visualizations")
    tabs = st.tabs([
        "Waveform",
        "MFCC",
        "Mel Spectrogram",
        "RMS Energy",
        "Pitch Contour",
        "Zero Crossing Rate"
    ])
    with tabs[0]:
        st.pyplot(plot_waveform(y, sr))
    with tabs[1]:
        st.pyplot(plot_mfcc(y, sr))
    with tabs[2]:
        st.pyplot(plot_mel_spectrogram(y, sr))
    with tabs[3]:
        st.pyplot(plot_intensity(y, sr))
    with tabs[4]:
        st.pyplot(plot_pitch(y, sr))
    with tabs[5]:
        st.pyplot(plot_zero_crossing(y, sr))