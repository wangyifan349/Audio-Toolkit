import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
# ============================================================
# Configuration
# ============================================================
audio_path = "example.wav"                                                     # Audio file path
# ============================================================
# Load audio
# ============================================================
audio_signal, sample_rate = librosa.load(audio_path, sr=None, mono=True)       # Load audio
duration = librosa.get_duration(y=audio_signal, sr=sample_rate)                # Duration (s)

print("=" * 70)
print("Audio Analysis Summary")
print("=" * 70)
print(f"File                : {audio_path}")
print(f"Sample Rate         : {sample_rate} Hz")
print(f"Duration            : {duration:.2f} s")
print(f"Samples             : {len(audio_signal)}")
print(f"Peak Amplitude      : {np.max(np.abs(audio_signal)):.4f}")
print(f"Mean Amplitude      : {np.mean(np.abs(audio_signal)):.4f}")

# ============================================================
# Time-domain features
# ============================================================

tempo, beat_frames = librosa.beat.beat_track(y=audio_signal, sr=sample_rate)          # Beat tracking
beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate)

onset_frames = librosa.onset.onset_detect(y=audio_signal, sr=sample_rate)              # Onset detection
onset_times = librosa.frames_to_time(onset_frames, sr=sample_rate)

rms = librosa.feature.rms(y=audio_signal)                                              # RMS energy
zcr = librosa.feature.zero_crossing_rate(audio_signal)                                 # Zero Crossing Rate

# ============================================================
# Frequency-domain features
# ============================================================

stft = librosa.stft(audio_signal)                                                      # Short-Time Fourier Transform
stft_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)

mel = librosa.feature.melspectrogram(y=audio_signal, sr=sample_rate)                   # Mel Spectrogram
mel_db = librosa.power_to_db(mel, ref=np.max)

cqt = np.abs(librosa.cqt(audio_signal, sr=sample_rate))                                # Constant-Q Transform
cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)

spectral_centroid = librosa.feature.spectral_centroid(
    y=audio_signal,
    sr=sample_rate,
)

spectral_bandwidth = librosa.feature.spectral_bandwidth(
    y=audio_signal,
    sr=sample_rate,
)

spectral_rolloff = librosa.feature.spectral_rolloff(
    y=audio_signal,
    sr=sample_rate,
)

spectral_contrast = librosa.feature.spectral_contrast(
    y=audio_signal,
    sr=sample_rate,
)

spectral_flatness = librosa.feature.spectral_flatness(
    y=audio_signal,
)

# ============================================================
# Musical features
# ============================================================

chromagram = librosa.feature.chroma_stft(
    y=audio_signal,
    sr=sample_rate,
)

mfcc = librosa.feature.mfcc(
    y=audio_signal,
    sr=sample_rate,
    n_mfcc=20,
)

harmonic_signal, percussive_signal = librosa.effects.hpss(audio_signal)                # Harmonic/Percussive separation

tonnetz = librosa.feature.tonnetz(
    y=harmonic_signal,
    sr=sample_rate,
)

# ============================================================
# Pitch estimation
# ============================================================

try:
    fundamental_frequency, voiced_flag, voiced_probability = librosa.pyin(
        audio_signal,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
    )

    valid_f0 = fundamental_frequency[~np.isnan(fundamental_frequency)]

    if len(valid_f0) > 0:
        mean_f0 = np.mean(valid_f0)
        min_f0 = np.min(valid_f0)
        max_f0 = np.max(valid_f0)
    else:
        mean_f0 = np.nan
        min_f0 = np.nan
        max_f0 = np.nan

except Exception:
    valid_f0 = np.array([])
    mean_f0 = np.nan
    min_f0 = np.nan
    max_f0 = np.nan

# ============================================================
# Feature summary
# ============================================================

print("\n" + "=" * 70)
print("Rhythm")
print("=" * 70)
print(f"Tempo               : {float(tempo):.2f} BPM")
print(f"Beat Count          : {len(beat_frames)}")
print(f"Onset Count         : {len(onset_frames)}")

print("\n" + "=" * 70)
print("Statistics")
print("=" * 70)
print(f"Mean RMS            : {rms.mean():.6f}")
print(f"Std RMS             : {rms.std():.6f}")

print(f"Mean ZCR            : {zcr.mean():.6f}")
print(f"Std ZCR             : {zcr.std():.6f}")

print(f"Mean Centroid       : {spectral_centroid.mean():.2f} Hz")
print(f"Std Centroid        : {spectral_centroid.std():.2f}")

print(f"Mean Bandwidth      : {spectral_bandwidth.mean():.2f} Hz")
print(f"Std Bandwidth       : {spectral_bandwidth.std():.2f}")

print(f"Mean Rolloff        : {spectral_rolloff.mean():.2f} Hz")
print(f"Std Rolloff         : {spectral_rolloff.std():.2f}")

print(f"Mean Contrast       : {spectral_contrast.mean():.4f}")
print(f"Std Contrast        : {spectral_contrast.std():.4f}")

print(f"Mean Flatness       : {spectral_flatness.mean():.6f}")
print(f"Std Flatness        : {spectral_flatness.std():.6f}")

print("\n" + "=" * 70)
print("Pitch")
print("=" * 70)
print(f"Mean F0             : {mean_f0:.2f} Hz")
print(f"Min F0              : {min_f0:.2f} Hz")
print(f"Max F0              : {max_f0:.2f} Hz")
print(f"Voiced Frames       : {len(valid_f0)}")

print("\n" + "=" * 70)
print("Feature Shapes")
print("=" * 70)
print(f"STFT                : {stft.shape}")
print(f"Mel Spectrogram     : {mel.shape}")
print(f"CQT                 : {cqt.shape}")
print(f"MFCC                : {mfcc.shape}")
print(f"Chromagram          : {chromagram.shape}")
print(f"Tonnetz             : {tonnetz.shape}")

# ============================================================
# Visualization
# ============================================================

plt.figure(figsize=(14, 3))
librosa.display.waveshow(audio_signal, sr=sample_rate)
plt.title("Waveform")
plt.tight_layout()

plt.figure(figsize=(14, 5))
librosa.display.specshow(
    stft_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="log",
)
plt.colorbar(format="%+2.0f dB")
plt.title("STFT Spectrogram")
plt.tight_layout()

plt.figure(figsize=(14, 5))
librosa.display.specshow(
    mel_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="mel",
)
plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")
plt.tight_layout()

plt.figure(figsize=(14, 5))
librosa.display.specshow(
    cqt_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="cqt_note",
)
plt.colorbar(format="%+2.0f dB")
plt.title("Constant-Q Transform")
plt.tight_layout()

plt.figure(figsize=(14, 4))
librosa.display.specshow(
    chromagram,
    sr=sample_rate,
    x_axis="time",
    y_axis="chroma",
)
plt.colorbar()
plt.title("Chromagram")
plt.tight_layout()

plt.figure(figsize=(14, 5))
librosa.display.specshow(
    mfcc,
    x_axis="time",
)
plt.colorbar()
plt.title("MFCC")
plt.tight_layout()

plt.figure(figsize=(14, 4))
plt.plot(rms[0])
plt.title("RMS Energy")
plt.xlabel("Frame")
plt.ylabel("Energy")
plt.tight_layout()

plt.figure(figsize=(14, 4))
plt.plot(spectral_centroid[0])
plt.title("Spectral Centroid")
plt.xlabel("Frame")
plt.ylabel("Hz")
plt.tight_layout()

plt.figure(figsize=(14, 4))
plt.plot(spectral_bandwidth[0])
plt.title("Spectral Bandwidth")
plt.xlabel("Frame")
plt.ylabel("Hz")
plt.tight_layout()

plt.figure(figsize=(14, 4))
plt.plot(spectral_rolloff[0])
plt.title("Spectral Rolloff")
plt.xlabel("Frame")
plt.ylabel("Hz")
plt.tight_layout()

if len(valid_f0) > 0:
    plt.figure(figsize=(14, 4))
    plt.plot(fundamental_frequency)
    plt.title("Fundamental Frequency (F0)")
    plt.xlabel("Frame")
    plt.ylabel("Hz")
    plt.tight_layout()

plt.show()
