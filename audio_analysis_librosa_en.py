
"""
audio_analysis_librosa.py

Comprehensive audio analysis using librosa.

Features:
1. Audio metadata
2. Waveform
3. STFT spectrogram
4. Mel spectrogram
5. Constant-Q Transform (CQT)
6. Tempo and beat tracking
7. Onset detection
8. RMS energy
9. Zero Crossing Rate (ZCR)
10. Spectral centroid
11. Spectral bandwidth
12. Spectral contrast
13. Spectral rolloff
14. Chroma features
15. Tonnetz
16. MFCC
17. Fundamental frequency (F0) estimation using pYIN
18. Harmonic/Percussive Source Separation (HPSS)
"""

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

AUDIO_PATH = "example.wav"


def print_statistics(feature_name: str, values: np.ndarray) -> None:
    """Print summary statistics for a feature."""
    values = np.asarray(values).flatten()
    print(f"\n{feature_name}")
    print("-" * 60)
    print(f"Mean : {values.mean():.4f}")
    print(f"Std  : {values.std():.4f}")
    print(f"Min  : {values.min():.4f}")
    print(f"Max  : {values.max():.4f}")


def main() -> None:
    print("=" * 70)
    print("Librosa Audio Analysis")
    print("=" * 70)

    audio_signal, sample_rate = librosa.load(AUDIO_PATH, sr=None, mono=True)
    duration_seconds = librosa.get_duration(y=audio_signal, sr=sample_rate)

    print("\n[Audio Metadata]")
    print(f"File           : {AUDIO_PATH}")
    print(f"Sample Rate    : {sample_rate} Hz")
    print(f"Duration       : {duration_seconds:.2f} s")
    print(f"Samples        : {len(audio_signal)}")

    plt.figure(figsize=(12, 3))
    librosa.display.waveshow(audio_signal, sr=sample_rate)
    plt.title("Waveform")

    stft_matrix = librosa.stft(audio_signal)
    spectrogram_db = librosa.amplitude_to_db(np.abs(stft_matrix), ref=np.max)

    plt.figure(figsize=(12, 5))
    librosa.display.specshow(
        spectrogram_db,
        sr=sample_rate,
        x_axis="time",
        y_axis="log",
    )
    plt.colorbar()
    plt.title("STFT Spectrogram")

    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio_signal,
        sr=sample_rate,
    )
    mel_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

    plt.figure(figsize=(12, 4))
    librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        x_axis="time",
        y_axis="mel",
    )
    plt.colorbar()
    plt.title("Mel Spectrogram")

    cqt = np.abs(librosa.cqt(audio_signal, sr=sample_rate))
    plt.figure(figsize=(12, 4))
    librosa.display.specshow(
        librosa.amplitude_to_db(cqt, ref=np.max),
        sr=sample_rate,
        x_axis="time",
        y_axis="cqt_note",
    )
    plt.colorbar()
    plt.title("Constant-Q Transform")

    tempo_bpm, beat_frames = librosa.beat.beat_track(
        y=audio_signal,
        sr=sample_rate,
    )

    onset_frames = librosa.onset.onset_detect(
        y=audio_signal,
        sr=sample_rate,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sample_rate)

    rms_energy = librosa.feature.rms(y=audio_signal)
    zero_crossing_rate = librosa.feature.zero_crossing_rate(audio_signal)
    spectral_centroid = librosa.feature.spectral_centroid(y=audio_signal, sr=sample_rate)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_signal, sr=sample_rate)
    spectral_contrast = librosa.feature.spectral_contrast(y=audio_signal, sr=sample_rate)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_signal, sr=sample_rate)
    chromagram = librosa.feature.chroma_stft(y=audio_signal, sr=sample_rate)
    mfcc = librosa.feature.mfcc(y=audio_signal, sr=sample_rate, n_mfcc=20)

    harmonic_signal, percussive_signal = librosa.effects.hpss(audio_signal)
    tonnetz = librosa.feature.tonnetz(y=harmonic_signal, sr=sample_rate)

    print("\n[Rhythm Analysis]")
    print(f"Tempo (BPM)    : {float(np.asarray(tempo_bpm)):.2f}")
    print(f"Beat Count     : {len(beat_frames)}")
    print(f"Onset Count    : {len(onset_times)}")

    print_statistics("RMS Energy", rms_energy)
    print_statistics("Zero Crossing Rate", zero_crossing_rate)
    print_statistics("Spectral Centroid", spectral_centroid)
    print_statistics("Spectral Bandwidth", spectral_bandwidth)
    print_statistics("Spectral Contrast", spectral_contrast)
    print_statistics("Spectral Rolloff", spectral_rolloff)

    print("\n[Feature Dimensions]")
    print(f"MFCC           : {mfcc.shape}")
    print(f"Chromagram     : {chromagram.shape}")
    print(f"Tonnetz        : {tonnetz.shape}")

    try:
        fundamental_frequency, voiced_flag, voiced_probability = librosa.pyin(
            audio_signal,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
        )

        valid_frequencies = fundamental_frequency[~np.isnan(fundamental_frequency)]

        print("\n[Fundamental Frequency]")
        if len(valid_frequencies):
            print(f"Mean F0        : {valid_frequencies.mean():.2f} Hz")
            print(f"Min F0         : {valid_frequencies.min():.2f} Hz")
            print(f"Max F0         : {valid_frequencies.max():.2f} Hz")
        else:
            print("No stable fundamental frequency detected.")

    except Exception as error:
        print(f"\npYIN failed: {error}")

    print("\n[Summary]")
    print("-" * 60)
    summary = {
        "Duration (s)": duration_seconds,
        "Sample Rate": sample_rate,
        "Tempo (BPM)": float(np.asarray(tempo_bpm)),
        "Mean RMS": rms_energy.mean(),
        "Mean ZCR": zero_crossing_rate.mean(),
        "Mean Centroid": spectral_centroid.mean(),
        "Mean Bandwidth": spectral_bandwidth.mean(),
        "Mean Rolloff": spectral_rolloff.mean(),
    }

    for key, value in summary.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key:<20}: {value:.4f}")
        else:
            print(f"{key:<20}: {value}")

    plt.show()


if __name__ == "__main__":
    main()
