"""
PyQt6 Librosa Audio Analyzer - Local Real-Time Version
This tool is designed for audio playback, real-time audio inspection, feature visualization, and automatic analysis export. It helps users understand the structure of an audio file by showing both time-domain and frequency-domain information while the audio is playing.
The tool can open an audio file, play, pause, and stop playback, and display local real-time analysis views around the current playback position. Instead of only showing one large full-file image, it focuses on the current playback area, making it easier to observe how the sound changes moment by moment.
It provides several visual analysis views, including Waveform, FFT Spectrum, Mel Spectrogram, MFCC, Chroma, Spectral Contrast, Feature Curves, and Pitch. These views can help users inspect loudness changes, frequency distribution, timbre characteristics, harmonic content, spectral texture, rhythm-related features, and pitch tendencies.
The Waveform view shows the signal amplitude over time and is useful for observing silence, peaks, fades, clipping-like shapes, and general audio structure. The FFT Spectrum view shows the strength of different frequency components in the current audio window, which helps identify bass, midrange, treble, hiss, rumble, or dominant frequency areas.
The Mel Spectrogram view shows how spectral energy changes over time using a perceptual frequency scale. It is useful for understanding the distribution of low, middle, and high-frequency energy. The MFCC view summarizes the broad spectral envelope of the sound and is useful for observing timbre-related characteristics. The Chroma view maps sound energy to the 12 musical pitch classes and is useful for rough harmonic or key-tendency observation.
The Spectral Contrast view shows differences between spectral peaks and valleys across frequency bands, which can help describe audio texture and separation. The Feature Curves view combines several common audio descriptors, such as energy, brightness, bandwidth, rolloff, flatness, and onset strength. The Pitch view estimates the fundamental frequency trend and is useful for inspecting voice or melodic material.
The tool is useful for music analysis, speech inspection, audio feature learning, sound comparison, dataset checking, basic music information retrieval experiments, and general audio visualization. It can help users quickly understand what is happening inside an audio file instead of relying only on listening.
The tool automatically saves complete analysis results, including human-readable reports, structured data, numerical arrays, and image files. This makes it useful not only as a visual desktop tool, but also as a lightweight audio analysis exporter for later review, documentation, or further experimentation.

"""
import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from PyQt6.QtCore import QObject, QThread, QTimer, QUrl, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import QApplication, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QProgressBar, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QTextEdit, QVBoxLayout, QWidget
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.colors import TwoSlopeNorm
FRAME_LENGTH = 2048
HOP_LENGTH = 512
LEFT_PANEL_WIDTH = 460
LIVE_WINDOW_SECONDS = 8.0
LIVE_REFRESH_MS = 280
LIVE_MATRIX_MAX_COLUMNS = 500
SAVE_MATRIX_MAX_COLUMNS = 1800
SAVE_PITCH_SECONDS = 120
MAX_WAVEFORM_DISPLAY_POINTS = 120_000
def sanitize_filename(value):
    value = Path(value).stem
    value = re.sub(r"[^\w\-.]+", "_", value, flags=re.UNICODE)
    return value.strip("._") or "audio"
def seconds_to_text(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
def milliseconds_to_time_text(milliseconds):
    return seconds_to_text(milliseconds / 1000)
def calculate_sha256(file_path, chunk_size=1024 * 1024):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as file_object:
        while True:
            chunk = file_object.read(chunk_size)
            if not chunk:
                break
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()
def numpy_to_json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): numpy_to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [numpy_to_json_value(item) for item in value]
    return value
def safe_float(value, default=0.0):
    try:
        return float(np.asarray(value).reshape(-1)[0])
    except Exception:
        return default
def safe_mean(values, default=0.0):
    try:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        return float(np.mean(values)) if values.size else default
    except Exception:
        return default
def safe_median(values, default=0.0):
    try:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else default
    except Exception:
        return default
def normalize_curve(values):
    values = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(values)
    if not finite_mask.any():
        return np.zeros_like(values)
    clean_values = values.copy()
    clean_values[~finite_mask] = np.nanmedian(clean_values[finite_mask])
    minimum = np.min(clean_values)
    maximum = np.max(clean_values)
    if np.isclose(minimum, maximum):
        return np.zeros_like(clean_values)
    return (clean_values - minimum) / (maximum - minimum)
def normalize_matrix_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    output = np.zeros_like(matrix, dtype=np.float64)
    for row_index in range(matrix.shape[0]):
        row = matrix[row_index]
        std_value = np.std(row)
        output[row_index] = 0.0 if std_value < 1e-9 else (row - np.mean(row)) / std_value
    return output
def percentile_limits(matrix, lower=2, upper=98, symmetric=False):
    matrix = np.asarray(matrix, dtype=np.float64)
    finite_values = matrix[np.isfinite(matrix)]
    if finite_values.size == 0:
        return -1.0, 1.0
    low_value = float(np.percentile(finite_values, lower))
    high_value = float(np.percentile(finite_values, upper))
    if np.isclose(low_value, high_value):
        low_value -= 1.0
        high_value += 1.0
    if symmetric:
        max_abs = max(abs(low_value), abs(high_value), 1e-9)
        return -max_abs, max_abs
    return low_value, high_value
def reduce_matrix_columns(matrix, max_columns):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[1] <= max_columns:
        return matrix
    step = int(np.ceil(matrix.shape[1] / max_columns))
    usable_columns = matrix.shape[1] // step * step
    if usable_columns <= 0:
        return matrix
    return matrix[:, :usable_columns].reshape(matrix.shape[0], -1, step).mean(axis=2)
def reduce_waveform(audio_data, sample_rate, max_points=MAX_WAVEFORM_DISPLAY_POINTS):
    if len(audio_data) <= max_points:
        time_axis = np.arange(len(audio_data)) / sample_rate
        return time_axis, audio_data
    selected_indices = np.linspace(0, len(audio_data) - 1, max_points).astype(np.int64)
    return selected_indices / sample_rate, audio_data[selected_indices]
def safe_feature(name, callback, fallback):
    try:
        return callback()
    except Exception as error:
        print(f"[Feature warning] {name} failed: {error}")
        return fallback
# ------------------------- Report and print helpers -------------------------
def print_section(title, lines):
    divider = "=" * 88
    print(divider)
    print(title)
    print(divider)
    for line in lines:
        print(line)
def build_global_report(report):
    source = report["source"]
    settings = report["analysis_settings"]
    features = report["global_features"]
    shapes = report["matrix_shapes"]
    lines = [
        f"File path: {source['file_path']}",
        f"File name: {source['file_name']}",
        f"File size: {source['file_size_bytes']} bytes",
        f"SHA256: {source['sha256']}",
        f"Container format: {source['container_format']}",
        f"Subtype: {source['container_subtype']}",
        f"Channels: {source['channels']}",
        f"Container sample rate: {source['container_sample_rate']} Hz",
        f"Librosa sample rate: {settings['loaded_sample_rate']} Hz",
        f"Total duration: {source['total_duration_seconds']:.2f} seconds",
        f"Analyzed duration: {source['analyzed_duration_seconds']:.2f} seconds",
        f"Frame length: {settings['frame_length']}",
        f"Hop length: {settings['hop_length']}",
        "",
        "GLOBAL / TIME-DOMAIN FEATURES",
        f"Global RMS: {features['global_rms']:.8f}",
        f"Peak amplitude: {features['peak_amplitude']:.8f}",
        f"Crest factor: {features['crest_factor']:.4f}",
        f"Average zero crossing rate: {features['average_zero_crossing_rate']:.8f}",
        "",
        "SPECTRAL FEATURES",
        f"Average spectral centroid: {features['average_spectral_centroid_hz']:.2f} Hz",
        f"Median spectral centroid: {features['median_spectral_centroid_hz']:.2f} Hz",
        f"Average spectral bandwidth: {features['average_spectral_bandwidth_hz']:.2f} Hz",
        f"Average spectral rolloff 85%: {features['average_rolloff_85_hz']:.2f} Hz",
        f"Average spectral flatness: {features['average_spectral_flatness']:.8f}",
        "",
        "MUSIC / TIMBRE FEATURES",
        f"Estimated tempo: {features['tempo_bpm']:.2f} BPM",
        f"Detected beats: {features['detected_beats']}",
        f"Pitch median: {features['pitch_median_hz']}",
        f"Pitch mean: {features['pitch_mean_hz']}",
        f"Dominant chroma: {features['dominant_chroma']}",
        "",
        "FULL SAVED FEATURE SHAPES",
        "Waveform: waveform_times + waveform_values",
        f"Mel: {shapes['mel_db']}",
        f"MFCC raw: {shapes['mfcc_raw']}",
        f"MFCC display: {shapes['mfcc_display']}",
        f"Chroma: {shapes['chroma']}",
        f"Spectral contrast: {shapes['spectral_contrast']}",
        "Feature curves: RMS / ZCR / Centroid / Bandwidth / Rolloff / Flatness / Onset",
        "Pitch: pitch_times + pitch_values",
    ]
    for index, peak in enumerate(report["frequency_peaks"], start=1):
        lines.append(f"Frequency peak {index:02d}: {peak['frequency_hz']:.2f} Hz, {peak['relative_db']:.2f} dB")
    lines.append("")
    lines.append("MFCC MEAN / STD")
    for key, values in report["mfcc_summary"].items():
        lines.append(f"{key}: mean={values['mean']:.4f}, std={values['std']:.4f}")
    return "\n".join(lines)
def print_saved_files(output_dir):
    output_dir = Path(output_dir)
    lines = [f"Output directory: {output_dir}"]
    for item in sorted(output_dir.iterdir()):
        lines.append(f"Saved: {item.name}")
    print_section("AUTO-SAVED ANALYSIS FILES", lines)
# ------------------------- Audio metadata and feature functions -------------------------
def read_container_metadata(file_path):
    metadata = {"channels": "Unknown", "frames": "Unknown", "container_sample_rate": "Unknown", "format": "Unknown", "subtype": "Unknown", "total_duration": 0.0}
    try:
        with sf.SoundFile(file_path) as audio_file:
            metadata["channels"] = audio_file.channels
            metadata["frames"] = audio_file.frames
            metadata["container_sample_rate"] = audio_file.samplerate
            metadata["format"] = audio_file.format
            metadata["subtype"] = audio_file.subtype
            if audio_file.samplerate:
                metadata["total_duration"] = audio_file.frames / audio_file.samplerate
    except Exception as error:
        metadata["read_error"] = str(error)
    return metadata
def compute_frequency_spectrum(audio_segment, sample_rate):
    audio_segment = np.asarray(audio_segment, dtype=np.float32)
    if audio_segment.size < 8:
        return np.array([]), np.array([])
    window = np.hanning(len(audio_segment))
    fft_values = np.fft.rfft(audio_segment * window)
    magnitude = np.abs(fft_values)
    frequencies = np.fft.rfftfreq(len(audio_segment), d=1 / sample_rate)
    valid_mask = (frequencies >= 20) & (frequencies <= min(24_000, sample_rate / 2))
    frequencies = frequencies[valid_mask]
    magnitude = magnitude[valid_mask]
    if magnitude.size == 0:
        return frequencies, magnitude
    magnitude_db = 20 * np.log10((magnitude / (np.max(magnitude) + 1e-12)) + 1e-12)
    return frequencies, magnitude_db
def top_frequency_peaks(audio_data, sample_rate, max_seconds=60, peak_count=10):
    max_samples = min(len(audio_data), int(sample_rate * max_seconds))
    frequencies, magnitude_db = compute_frequency_spectrum(audio_data[:max_samples], sample_rate)
    if frequencies.size == 0 or magnitude_db.size == 0:
        return []
    peak_count = min(peak_count, magnitude_db.size)
    peak_indices = np.argpartition(magnitude_db, -peak_count)[-peak_count:]
    sorted_indices = peak_indices[np.argsort(magnitude_db[peak_indices])[::-1]]
    return [(float(frequencies[index]), float(magnitude_db[index])) for index in sorted_indices]
def get_audio_window(audio_data, sample_rate, center_seconds, window_seconds):
    total_samples = len(audio_data)
    window_samples = int(window_seconds * sample_rate)
    center_sample = int(center_seconds * sample_rate)
    start_sample = max(0, center_sample - window_samples // 2)
    end_sample = min(total_samples, start_sample + window_samples)
    if end_sample - start_sample < window_samples:
        start_sample = max(0, end_sample - window_samples)
    return audio_data[start_sample:end_sample], start_sample / sample_rate, end_sample / sample_rate
def compute_global_scalar_features(file_path, max_analysis_seconds, status_callback=None):
    def emit_status(message):
        print(message)
        if status_callback:
            status_callback(message)
    file_path = str(file_path)
    emit_status("Calculating SHA256...")
    file_sha256 = calculate_sha256(file_path)
    file_size_bytes = os.path.getsize(file_path)
    metadata = read_container_metadata(file_path)
    load_duration = None if max_analysis_seconds <= 0 else max_analysis_seconds
    emit_status("Loading audio for analysis...")
    audio_data, sample_rate = librosa.load(file_path, sr=None, mono=True, duration=load_duration)
    audio_data = np.asarray(audio_data, dtype=np.float32)
    if audio_data.size == 0:
        raise ValueError("The selected file has no readable audio samples.")
    analyzed_duration = librosa.get_duration(y=audio_data, sr=sample_rate)
    frame_count_estimate = max(1, 1 + len(audio_data) // HOP_LENGTH)
    fallback_curve = np.zeros(frame_count_estimate, dtype=np.float32)
    emit_status("Computing lightweight global features...")
    rms = safe_feature("RMS", lambda: librosa.feature.rms(y=audio_data, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    zcr = safe_feature("ZCR", lambda: librosa.feature.zero_crossing_rate(audio_data, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    centroid = safe_feature("Spectral centroid", lambda: librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    bandwidth = safe_feature("Spectral bandwidth", lambda: librosa.feature.spectral_bandwidth(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    rolloff = safe_feature("Spectral rolloff", lambda: librosa.feature.spectral_rolloff(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, roll_percent=0.85)[0], fallback_curve)
    flatness = safe_feature("Spectral flatness", lambda: librosa.feature.spectral_flatness(y=audio_data, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    onset_envelope = safe_feature("Onset strength", lambda: librosa.onset.onset_strength(y=audio_data, sr=sample_rate, hop_length=HOP_LENGTH), fallback_curve)
    tempo, beat_frames = safe_feature("Beat tracking", lambda: librosa.beat.beat_track(y=audio_data, sr=sample_rate, hop_length=HOP_LENGTH), (0.0, np.array([], dtype=np.int64)))
    tempo = safe_float(tempo)
    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=HOP_LENGTH)
    peaks = top_frequency_peaks(audio_data, sample_rate)
    feature_frame_count = max(len(rms), len(zcr), len(centroid), len(bandwidth), len(rolloff), len(flatness), len(onset_envelope))
    feature_times = librosa.frames_to_time(np.arange(feature_frame_count), sr=sample_rate, hop_length=HOP_LENGTH)
    global_feature_curves = {
        "RMS loudness": (feature_times[: len(rms)], normalize_curve(rms)),
        "Zero crossing": (feature_times[: len(zcr)], normalize_curve(zcr)),
        "Spectral centroid": (feature_times[: len(centroid)], normalize_curve(centroid)),
        "Spectral bandwidth": (feature_times[: len(bandwidth)], normalize_curve(bandwidth)),
        "Rolloff 85%": (feature_times[: len(rolloff)], normalize_curve(rolloff)),
        "Flatness": (feature_times[: len(flatness)], normalize_curve(flatness)),
        "Onset strength": (feature_times[: len(onset_envelope)], normalize_curve(onset_envelope)),
    }
    peak_amplitude = float(np.max(np.abs(audio_data)))
    global_rms = float(np.sqrt(np.mean(audio_data ** 2)))
    crest_factor = float(peak_amplitude / (global_rms + 1e-12))
    report = {
        "source": {
            "file_path": file_path,
            "file_name": os.path.basename(file_path),
            "file_size_bytes": file_size_bytes,
            "sha256": file_sha256,
            "container_format": metadata.get("format"),
            "container_subtype": metadata.get("subtype"),
            "channels": metadata.get("channels"),
            "container_sample_rate": metadata.get("container_sample_rate"),
            "container_frames": metadata.get("frames"),
            "total_duration_seconds": float(metadata.get("total_duration", analyzed_duration)),
            "analyzed_duration_seconds": float(analyzed_duration),
        },
        "analysis_settings": {"frame_length": FRAME_LENGTH, "hop_length": HOP_LENGTH, "max_analysis_seconds": max_analysis_seconds, "mono": True, "loaded_sample_rate": sample_rate, "live_window_seconds": LIVE_WINDOW_SECONDS},
        "global_features": {
            "global_rms": global_rms,
            "peak_amplitude": peak_amplitude,
            "crest_factor": crest_factor,
            "average_zero_crossing_rate": safe_mean(zcr),
            "average_spectral_centroid_hz": safe_mean(centroid),
            "median_spectral_centroid_hz": safe_median(centroid),
            "average_spectral_bandwidth_hz": safe_mean(bandwidth),
            "average_rolloff_85_hz": safe_mean(rolloff),
            "average_spectral_flatness": safe_mean(flatness),
            "tempo_bpm": tempo,
            "detected_beats": int(len(beat_times)),
            "pitch_median_hz": None,
            "pitch_mean_hz": None,
            "dominant_chroma": "computed in save thread",
        },
        "frequency_peaks": [{"frequency_hz": frequency, "relative_db": level} for frequency, level in peaks],
        "mfcc_summary": {},
        "matrix_shapes": {"mel_db": "computed and saved in save thread", "mfcc_raw": "computed and saved in save thread", "mfcc_display": "computed and saved in save thread", "chroma": "computed and saved in save thread", "spectral_contrast": "computed and saved in save thread"},
    }
    summary_text = build_global_report(report)
    print_section("GLOBAL AUDIO ANALYSIS REPORT", summary_text.splitlines())
    return {"audio_data": audio_data, "sample_rate": sample_rate, "duration": analyzed_duration, "beat_times": beat_times, "global_feature_curves": global_feature_curves, "report": report, "summary_text": summary_text, "file_sha256": file_sha256, "source_file_path": file_path}
def compute_local_payload(audio_data, sample_rate, center_seconds, view_name):
    segment, start_seconds, end_seconds = get_audio_window(audio_data, sample_rate, center_seconds, LIVE_WINDOW_SECONDS)
    local_time_axis = np.linspace(start_seconds, end_seconds, num=len(segment), endpoint=False)
    payload = {"view_name": view_name, "start_seconds": start_seconds, "end_seconds": end_seconds, "center_seconds": center_seconds, "duration": end_seconds - start_seconds}
    if segment.size < 16:
        payload.update({"kind": "message", "message": "Not enough audio data in this window."})
        return payload
    if view_name == "Waveform":
        payload.update({"kind": "waveform", "time_axis": local_time_axis, "values": segment})
        return payload
    if view_name == "Live Spectrum":
        frequencies, magnitude_db = compute_frequency_spectrum(segment, sample_rate)
        payload.update({"kind": "spectrum", "frequencies": frequencies, "magnitude_db": magnitude_db})
        return payload
    frame_count_estimate = max(1, 1 + len(segment) // HOP_LENGTH)
    fallback_curve = np.zeros(frame_count_estimate, dtype=np.float32)
    if view_name == "Mel Spectrogram":
        mel_power = safe_feature("Local Mel", lambda: librosa.feature.melspectrogram(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, n_mels=128, power=2.0), np.zeros((128, frame_count_estimate), dtype=np.float32))
        mel_db = librosa.power_to_db(mel_power, ref=np.max)
        payload.update({"kind": "matrix", "matrix": reduce_matrix_columns(mel_db, LIVE_MATRIX_MAX_COLUMNS), "title": f"Local Mel spectrogram: {start_seconds:.2f}s - {end_seconds:.2f}s", "y_label": "Mel band", "colorbar_label": "dB", "cmap": "magma", "symmetric": False, "annotation": "Current local window only. Low bands = bass, high bands = treble."})
        return payload
    if view_name == "MFCC":
        mel_power = safe_feature("Local Mel for MFCC", lambda: librosa.feature.melspectrogram(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, n_mels=128, power=2.0), np.zeros((128, frame_count_estimate), dtype=np.float32))
        mel_db = librosa.power_to_db(mel_power, ref=np.max)
        mfcc = safe_feature("Local MFCC", lambda: librosa.feature.mfcc(S=mel_db, sr=sample_rate, n_mfcc=20), np.zeros((20, mel_db.shape[1]), dtype=np.float32))
        payload.update({"kind": "matrix", "matrix": reduce_matrix_columns(normalize_matrix_rows(mfcc), LIVE_MATRIX_MAX_COLUMNS), "title": f"Local MFCC, row-normalized: {start_seconds:.2f}s - {end_seconds:.2f}s", "y_label": "MFCC index", "colorbar_label": "Normalized value", "cmap": "coolwarm", "symmetric": True, "annotation": "MFCC is local timbre/spectral-envelope shape. Rows are normalized for readability."})
        return payload
    if view_name == "Chroma":
        chroma = safe_feature("Local Chroma", lambda: librosa.feature.chroma_stft(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH), np.zeros((12, frame_count_estimate), dtype=np.float32))
        payload.update({"kind": "matrix", "matrix": reduce_matrix_columns(chroma, LIVE_MATRIX_MAX_COLUMNS), "title": f"Local Chroma: {start_seconds:.2f}s - {end_seconds:.2f}s", "y_label": "Pitch class", "colorbar_label": "Energy", "cmap": "plasma", "symmetric": False, "y_tick_labels": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], "annotation": "Local 12 pitch-class energy. Useful for harmony/key tendencies."})
        return payload
    if view_name == "Spectral Contrast":
        contrast = safe_feature("Local spectral contrast", lambda: librosa.feature.spectral_contrast(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH), np.zeros((7, frame_count_estimate), dtype=np.float32))
        payload.update({"kind": "matrix", "matrix": reduce_matrix_columns(contrast, LIVE_MATRIX_MAX_COLUMNS), "title": f"Local Spectral Contrast: {start_seconds:.2f}s - {end_seconds:.2f}s", "y_label": "Frequency band", "colorbar_label": "Contrast", "cmap": "cividis", "symmetric": False, "annotation": "Local contrast between spectral peaks and valleys."})
        return payload
    if view_name == "Feature Curves":
        rms = safe_feature("Local RMS", lambda: librosa.feature.rms(y=segment, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
        zcr = safe_feature("Local ZCR", lambda: librosa.feature.zero_crossing_rate(segment, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
        centroid = safe_feature("Local centroid", lambda: librosa.feature.spectral_centroid(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
        bandwidth = safe_feature("Local bandwidth", lambda: librosa.feature.spectral_bandwidth(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
        rolloff = safe_feature("Local rolloff", lambda: librosa.feature.spectral_rolloff(y=segment, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, roll_percent=0.85)[0], fallback_curve)
        flatness = safe_feature("Local flatness", lambda: librosa.feature.spectral_flatness(y=segment, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
        onset = safe_feature("Local onset", lambda: librosa.onset.onset_strength(y=segment, sr=sample_rate, hop_length=HOP_LENGTH), fallback_curve)
        max_length = max(len(rms), len(zcr), len(centroid), len(bandwidth), len(rolloff), len(flatness), len(onset))
        absolute_times = start_seconds + librosa.frames_to_time(np.arange(max_length), sr=sample_rate, hop_length=HOP_LENGTH)
        payload.update({"kind": "curves", "curves": {"RMS": (absolute_times[: len(rms)], normalize_curve(rms)), "ZCR": (absolute_times[: len(zcr)], normalize_curve(zcr)), "Centroid": (absolute_times[: len(centroid)], normalize_curve(centroid)), "Bandwidth": (absolute_times[: len(bandwidth)], normalize_curve(bandwidth)), "Rolloff": (absolute_times[: len(rolloff)], normalize_curve(rolloff)), "Flatness": (absolute_times[: len(flatness)], normalize_curve(flatness)), "Onset": (absolute_times[: len(onset)], normalize_curve(onset))}, "title": f"Local Feature Curves: {start_seconds:.2f}s - {end_seconds:.2f}s"})
        return payload
    if view_name == "Pitch":
        pitch_values = safe_feature("Local YIN pitch", lambda: librosa.yin(segment, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sample_rate, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH), np.array([], dtype=np.float32))
        pitch_times = start_seconds + librosa.frames_to_time(np.arange(len(pitch_values)), sr=sample_rate, hop_length=HOP_LENGTH) if pitch_values.size else np.array([], dtype=np.float32)
        payload.update({"kind": "pitch", "pitch_times": pitch_times, "pitch_values": pitch_values, "title": f"Local Pitch by YIN: {start_seconds:.2f}s - {end_seconds:.2f}s"})
        return payload
    payload.update({"kind": "message", "message": f"No renderer for view: {view_name}"})
    return payload
# ------------------------- Full saving computation -------------------------
def compute_full_save_features(audio_data, sample_rate, global_result):
    audio_data = np.asarray(audio_data, dtype=np.float32)
    duration = librosa.get_duration(y=audio_data, sr=sample_rate)
    waveform_times, waveform_values = reduce_waveform(audio_data, sample_rate)
    spectrum_frequencies, spectrum_db = compute_frequency_spectrum(audio_data[: min(len(audio_data), int(sample_rate * 60))], sample_rate)
    frame_count_estimate = max(1, 1 + len(audio_data) // HOP_LENGTH)
    fallback_curve = np.zeros(frame_count_estimate, dtype=np.float32)
    rms = safe_feature("Full RMS", lambda: librosa.feature.rms(y=audio_data, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    zcr = safe_feature("Full ZCR", lambda: librosa.feature.zero_crossing_rate(audio_data, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    centroid = safe_feature("Full centroid", lambda: librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    bandwidth = safe_feature("Full bandwidth", lambda: librosa.feature.spectral_bandwidth(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    rolloff = safe_feature("Full rolloff", lambda: librosa.feature.spectral_rolloff(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, roll_percent=0.85)[0], fallback_curve)
    flatness = safe_feature("Full flatness", lambda: librosa.feature.spectral_flatness(y=audio_data, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)[0], fallback_curve)
    onset = safe_feature("Full onset", lambda: librosa.onset.onset_strength(y=audio_data, sr=sample_rate, hop_length=HOP_LENGTH), fallback_curve)
    mel_power = safe_feature("Full Mel", lambda: librosa.feature.melspectrogram(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, n_mels=128, power=2.0), np.zeros((128, frame_count_estimate), dtype=np.float32))
    mel_db = librosa.power_to_db(mel_power, ref=np.max)
    mfcc_raw = safe_feature("Full MFCC", lambda: librosa.feature.mfcc(S=mel_db, sr=sample_rate, n_mfcc=20), np.zeros((20, mel_db.shape[1]), dtype=np.float32))
    mfcc_display = normalize_matrix_rows(mfcc_raw)
    chroma = safe_feature("Full Chroma", lambda: librosa.feature.chroma_stft(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH), np.zeros((12, mel_db.shape[1]), dtype=np.float32))
    spectral_contrast = safe_feature("Full spectral contrast", lambda: librosa.feature.spectral_contrast(y=audio_data, sr=sample_rate, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH), np.zeros((7, mel_db.shape[1]), dtype=np.float32))
    pitch_audio = audio_data[: min(len(audio_data), int(sample_rate * SAVE_PITCH_SECONDS))]
    pitch_values = safe_feature("Full pitch", lambda: librosa.yin(pitch_audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sample_rate, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH), np.array([], dtype=np.float32))
    pitch_times = librosa.frames_to_time(np.arange(len(pitch_values)), sr=sample_rate, hop_length=HOP_LENGTH) if pitch_values.size else np.array([], dtype=np.float32)
    feature_frame_count = max(len(rms), len(zcr), len(centroid), len(bandwidth), len(rolloff), len(flatness), len(onset))
    feature_times = librosa.frames_to_time(np.arange(feature_frame_count), sr=sample_rate, hop_length=HOP_LENGTH)
    feature_curves = {"RMS": (feature_times[: len(rms)], normalize_curve(rms)), "ZCR": (feature_times[: len(zcr)], normalize_curve(zcr)), "Centroid": (feature_times[: len(centroid)], normalize_curve(centroid)), "Bandwidth": (feature_times[: len(bandwidth)], normalize_curve(bandwidth)), "Rolloff": (feature_times[: len(rolloff)], normalize_curve(rolloff)), "Flatness": (feature_times[: len(flatness)], normalize_curve(flatness)), "Onset": (feature_times[: len(onset)], normalize_curve(onset))}
    chroma_labels = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    dominant_chroma = chroma_labels[int(np.argmax(np.mean(chroma, axis=1)))]
    valid_pitch = pitch_values[np.isfinite(pitch_values)] if pitch_values.size else np.array([])
    pitch_median = float(np.median(valid_pitch)) if valid_pitch.size else None
    pitch_mean = float(np.mean(valid_pitch)) if valid_pitch.size else None
    mfcc_means = np.mean(mfcc_raw, axis=1)
    mfcc_stds = np.std(mfcc_raw, axis=1)
    report = global_result["report"]
    report["global_features"]["pitch_median_hz"] = pitch_median
    report["global_features"]["pitch_mean_hz"] = pitch_mean
    report["global_features"]["dominant_chroma"] = dominant_chroma
    report["mfcc_summary"] = {f"mfcc_{index + 1:02d}": {"mean": float(mfcc_means[index]), "std": float(mfcc_stds[index])} for index in range(len(mfcc_means))}
    report["matrix_shapes"] = {"mel_db": list(mel_db.shape), "mfcc_raw": list(mfcc_raw.shape), "mfcc_display": list(mfcc_display.shape), "chroma": list(chroma.shape), "spectral_contrast": list(spectral_contrast.shape)}
    return {"duration": duration, "waveform_times": waveform_times, "waveform_values": waveform_values, "spectrum_frequencies": spectrum_frequencies, "spectrum_db": spectrum_db, "mel_db": reduce_matrix_columns(mel_db, SAVE_MATRIX_MAX_COLUMNS), "mfcc_raw": reduce_matrix_columns(mfcc_raw, SAVE_MATRIX_MAX_COLUMNS), "mfcc_display": reduce_matrix_columns(mfcc_display, SAVE_MATRIX_MAX_COLUMNS), "chroma": reduce_matrix_columns(chroma, SAVE_MATRIX_MAX_COLUMNS), "spectral_contrast": reduce_matrix_columns(spectral_contrast, SAVE_MATRIX_MAX_COLUMNS), "feature_curves": feature_curves, "pitch_times": pitch_times, "pitch_values": pitch_values, "summary_text": build_global_report(report), "report": report, "chroma_labels": chroma_labels}
# ------------------------- Drawing helpers -------------------------
def prepare_standard_figure(figure):
    figure.subplots_adjust(left=0.08, right=0.92, top=0.88, bottom=0.12)
def prepare_matrix_figure(figure):
    figure.subplots_adjust(left=0.08, right=0.86, top=0.86, bottom=0.12)
def draw_waveform_figure(figure, time_axis, values, title):
    prepare_standard_figure(figure)
    axis = figure.add_subplot(111)
    axis.plot(time_axis, values, linewidth=0.75)
    axis.set_title(title)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Amplitude")
    axis.grid(True, alpha=0.25)
    axis.text(0.01, 0.96, "Local waveform around current playback position.", transform=axis.transAxes, va="top", fontsize=9, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72})
def draw_spectrum_figure(figure, frequencies, magnitude_db, title):
    prepare_standard_figure(figure)
    axis = figure.add_subplot(111)
    if len(frequencies) and len(magnitude_db):
        axis.plot(frequencies, magnitude_db, linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("Relative magnitude (dB)")
    axis.set_xlim(20, min(20_000, frequencies[-1] if len(frequencies) else 20_000))
    axis.set_ylim(-120, 3)
    axis.grid(True, alpha=0.25)
    axis.text(0.01, 0.96, "Local FFT. Peaks show strong frequency components in the current window.", transform=axis.transAxes, va="top", fontsize=9, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72})
def draw_matrix_figure(figure, matrix, title, y_label, start_seconds, end_seconds, colorbar_label, cmap, symmetric=False, y_tick_labels=None, annotation=None):
    prepare_matrix_figure(figure)
    axis = figure.add_subplot(111)
    if matrix is None or np.asarray(matrix).size == 0:
        axis.text(0.5, 0.5, "No data", ha="center", va="center")
        axis.axis("off")
        return
    matrix = np.asarray(matrix)
    vmin, vmax = percentile_limits(matrix, 2, 98, symmetric=symmetric)
    extent = [start_seconds, end_seconds, -0.5, matrix.shape[0] - 0.5]
    if symmetric:
        image = axis.imshow(matrix, aspect="auto", origin="lower", interpolation="nearest", extent=extent, cmap=cmap, norm=TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax))
    else:
        image = axis.imshow(matrix, aspect="auto", origin="lower", interpolation="nearest", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_title(title)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel(y_label)
    if y_tick_labels:
        axis.set_yticks(np.arange(len(y_tick_labels)))
        axis.set_yticklabels(y_tick_labels)
    if annotation:
        axis.text(0.01, 0.96, annotation, transform=axis.transAxes, va="top", fontsize=8, wrap=True, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72})
    figure.colorbar(image, ax=axis, label=colorbar_label, fraction=0.035, pad=0.025)
def draw_curves_figure(figure, curves, title):
    prepare_standard_figure(figure)
    axis = figure.add_subplot(111)
    for label, (time_axis, values) in curves.items():
        if len(time_axis) and len(values):
            axis.plot(time_axis, values, linewidth=0.9, label=label)
    axis.set_title(title)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Normalized value")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="upper right", fontsize=8)
    axis.text(0.01, 0.96, "Local feature curves. All curves are normalized to 0-1.", transform=axis.transAxes, va="top", fontsize=9, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72})
def draw_pitch_figure(figure, pitch_times, pitch_values, title):
    prepare_standard_figure(figure)
    axis = figure.add_subplot(111)
    if len(pitch_times) and len(pitch_values):
        axis.plot(pitch_times, pitch_values, linewidth=0.9)
    axis.set_title(title)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Frequency (Hz)")
    axis.grid(True, alpha=0.25)
    axis.text(0.01, 0.96, "Local YIN pitch estimate. Complex music can produce unstable pitch values.", transform=axis.transAxes, va="top", fontsize=9, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72})
# ------------------------- Worker threads -------------------------
class BasicAnalysisWorker(QObject):
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    status = pyqtSignal(str)
    def __init__(self, file_path, max_analysis_seconds):
        super().__init__()
        self.file_path = file_path
        self.max_analysis_seconds = max_analysis_seconds
    @pyqtSlot()
    def run(self):
        try:
            self.finished.emit(compute_global_scalar_features(self.file_path, self.max_analysis_seconds, status_callback=self.status.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())
class LocalFeatureWorker(QObject):
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    def __init__(self, audio_data, sample_rate):
        super().__init__()
        self.audio_data = audio_data
        self.sample_rate = sample_rate
    @pyqtSlot(float, str)
    def compute(self, center_seconds, view_name):
        try:
            self.finished.emit(compute_local_payload(self.audio_data, self.sample_rate, center_seconds, view_name))
        except Exception:
            self.failed.emit(traceback.format_exc())
class SaveWorker(QObject):
    finished = pyqtSignal(str)
    failed = pyqtSignal(str)
    status = pyqtSignal(str)
    def __init__(self, global_result, output_root):
        super().__init__()
        self.global_result = global_result
        self.output_root = Path(output_root)
    @pyqtSlot()
    def run(self):
        try:
            self.finished.emit(str(self.save_all()))
        except Exception:
            self.failed.emit(traceback.format_exc())
    def save_all(self):
        source_file_path = self.global_result["source_file_path"]
        file_sha256 = self.global_result["file_sha256"]
        output_dir = self.output_root / f"{sanitize_filename(source_file_path)}_{file_sha256[:16]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.status.emit("Computing full save features in save thread...")
        full = compute_full_save_features(self.global_result["audio_data"], self.global_result["sample_rate"], self.global_result)
        self.status.emit("Saving TXT report...")
        with open(output_dir / "analysis_summary.txt", "w", encoding="utf-8") as file_object:
            file_object.write(full["summary_text"])
        self.status.emit("Saving JSON report...")
        with open(output_dir / "analysis_report.json", "w", encoding="utf-8") as file_object:
            json.dump(numpy_to_json_value(full["report"]), file_object, ensure_ascii=False, indent=2)
        self.status.emit("Saving NPZ arrays...")
        curves_to_save = {}
        for label, (time_axis, values) in full["feature_curves"].items():
            clean_label = sanitize_filename(label)
            curves_to_save[f"{clean_label}_time"] = np.asarray(time_axis)
            curves_to_save[f"{clean_label}_value"] = np.asarray(values)
        np.savez_compressed(output_dir / "analysis_arrays.npz", waveform_times=full["waveform_times"], waveform_values=full["waveform_values"], spectrum_frequencies=full["spectrum_frequencies"], spectrum_db=full["spectrum_db"], mel_db=full["mel_db"], mfcc_raw=full["mfcc_raw"], mfcc_display=full["mfcc_display"], chroma=full["chroma"], spectral_contrast=full["spectral_contrast"], pitch_times=full["pitch_times"], pitch_values=full["pitch_values"], **curves_to_save)
        self.status.emit("Saving PNG figures...")
        self.save_png(output_dir / "waveform.png", lambda figure: draw_waveform_figure(figure, full["waveform_times"], full["waveform_values"], "Full waveform"))
        self.save_png(output_dir / "global_spectrum.png", lambda figure: draw_spectrum_figure(figure, full["spectrum_frequencies"], full["spectrum_db"], "Global FFT spectrum"))
        self.save_png(output_dir / "mel_spectrogram.png", lambda figure: draw_matrix_figure(figure, full["mel_db"], "Full Mel spectrogram", "Mel band", 0, full["duration"], "dB", "magma", annotation="Full-song Mel spectrogram. Low bands = bass; high bands = treble."))
        self.save_png(output_dir / "mfcc.png", lambda figure: draw_matrix_figure(figure, full["mfcc_display"], "Full MFCC, row-normalized for readability", "MFCC index", 0, full["duration"], "Normalized value", "coolwarm", symmetric=True, annotation="Full-song MFCC display. Raw MFCC is stored in NPZ as mfcc_raw."))
        self.save_png(output_dir / "chroma.png", lambda figure: draw_matrix_figure(figure, full["chroma"], "Full Chroma", "Pitch class", 0, full["duration"], "Energy", "plasma", y_tick_labels=full["chroma_labels"], annotation="Full-song Chroma. Useful for harmony/key tendencies."))
        self.save_png(output_dir / "spectral_contrast.png", lambda figure: draw_matrix_figure(figure, full["spectral_contrast"], "Full Spectral Contrast", "Frequency band", 0, full["duration"], "Contrast", "cividis", annotation="Full-song spectral contrast."))
        self.save_png(output_dir / "feature_curves.png", lambda figure: draw_curves_figure(figure, full["feature_curves"], "Full normalized feature curves"))
        self.save_png(output_dir / "pitch.png", lambda figure: draw_pitch_figure(figure, full["pitch_times"], full["pitch_values"], "Full pitch estimate"))
        manifest = {"created_at": datetime.now().isoformat(timespec="seconds"), "source_file": source_file_path, "sha256": file_sha256, "saved_files": sorted([item.name for item in output_dir.iterdir()])}
        with open(output_dir / "manifest.json", "w", encoding="utf-8") as file_object:
            json.dump(manifest, file_object, ensure_ascii=False, indent=2)
        print_section("FULL SAVED ANALYSIS REPORT", full["summary_text"].splitlines())
        print_saved_files(output_dir)
        return output_dir
    def save_png(self, output_path, draw_callback):
        figure = Figure(figsize=(12, 7), dpi=120)
        FigureCanvasAgg(figure)
        draw_callback(figure)
        figure.savefig(output_path, dpi=160)
        print(f"Saved PNG: {output_path}")
# ------------------------- Matplotlib canvas -------------------------
class PlotCanvas(FigureCanvas):
    def __init__(self):
        self.figure = Figure(figsize=(9, 6), dpi=100)
        super().__init__(self.figure)
        self.setMinimumSize(760, 540)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    def show_message(self, message):
        self.figure.clear()
        prepare_standard_figure(self.figure)
        axis = self.figure.add_subplot(111)
        axis.text(0.5, 0.5, message, ha="center", va="center", fontsize=13)
        axis.axis("off")
        self.draw_idle()
    def render_payload(self, payload):
        self.figure.clear()
        kind = payload.get("kind")
        if kind == "message":
            self.show_message(payload.get("message", "No data."))
        elif kind == "waveform":
            draw_waveform_figure(self.figure, payload["time_axis"], payload["values"], f"Local waveform: {payload['start_seconds']:.2f}s - {payload['end_seconds']:.2f}s")
            self.draw_idle()
        elif kind == "spectrum":
            draw_spectrum_figure(self.figure, payload["frequencies"], payload["magnitude_db"], f"Local FFT spectrum: {payload['start_seconds']:.2f}s - {payload['end_seconds']:.2f}s")
            self.draw_idle()
        elif kind == "matrix":
            draw_matrix_figure(self.figure, payload["matrix"], payload["title"], payload["y_label"], payload["start_seconds"], payload["end_seconds"], payload["colorbar_label"], payload["cmap"], symmetric=payload.get("symmetric", False), y_tick_labels=payload.get("y_tick_labels"), annotation=payload.get("annotation"))
            self.draw_idle()
        elif kind == "curves":
            draw_curves_figure(self.figure, payload["curves"], payload["title"])
            self.draw_idle()
        elif kind == "pitch":
            draw_pitch_figure(self.figure, payload["pitch_times"], payload["pitch_values"], payload["title"])
            self.draw_idle()
        else:
            self.show_message("Unknown payload.")
# ------------------------- Main window -------------------------
class AudioAnalyzerWindow(QMainWindow):
    local_feature_request = pyqtSignal(float, str)
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyQt6 Librosa Audio Analyzer - Local Realtime Version")
        self.resize(1420, 880)
        self.setMinimumSize(1180, 760)
        self.current_file_path = None
        self.basic_analysis_thread = None
        self.basic_analysis_worker = None
        self.local_feature_thread = None
        self.local_feature_worker = None
        self.local_feature_busy = False
        self.last_requested_view = None
        self.last_requested_second = -999.0
        self.save_thread = None
        self.save_worker = None
        self.media_duration = 0
        self.global_result = None
        self.media_player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.7)
        self.media_player.setAudioOutput(self.audio_output)
        self.open_button = QPushButton("Open audio")
        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.stop_button = QPushButton("Stop")
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setRange(0, 0)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(70)
        self.time_label = QLabel("00:00 / 00:00")
        self.status_label = QLabel("Ready.")
        self.save_label = QLabel("Auto-save: not started.")
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.max_seconds_spin = QSpinBox()
        self.max_seconds_spin.setRange(0, 7200)
        self.max_seconds_spin.setValue(300)
        self.max_seconds_spin.setSuffix(" sec")
        self.max_seconds_spin.setToolTip("0 means full-file analysis.")
        self.info_box = QTextEdit()
        self.info_box.setReadOnly(True)
        self.info_box.setMinimumHeight(420)
        self.info_box.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.waveform_canvas = PlotCanvas()
        self.spectrum_canvas = PlotCanvas()
        self.mel_canvas = PlotCanvas()
        self.mfcc_canvas = PlotCanvas()
        self.chroma_canvas = PlotCanvas()
        self.contrast_canvas = PlotCanvas()
        self.curves_canvas = PlotCanvas()
        self.pitch_canvas = PlotCanvas()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.waveform_canvas, "Waveform")
        self.tabs.addTab(self.spectrum_canvas, "Live Spectrum")
        self.tabs.addTab(self.mel_canvas, "Mel Spectrogram")
        self.tabs.addTab(self.mfcc_canvas, "MFCC")
        self.tabs.addTab(self.chroma_canvas, "Chroma")
        self.tabs.addTab(self.contrast_canvas, "Spectral Contrast")
        self.tabs.addTab(self.curves_canvas, "Feature Curves")
        self.tabs.addTab(self.pitch_canvas, "Pitch")
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(LIVE_REFRESH_MS)
        self.initialize_empty_plots()
        self.build_layout()
        self.connect_signals()
        self.apply_dark_theme()
    def initialize_empty_plots(self):
        for canvas in self.get_all_canvases():
            canvas.show_message("Open an audio file to analyze.")
    def get_all_canvases(self):
        return [self.waveform_canvas, self.spectrum_canvas, self.mel_canvas, self.mfcc_canvas, self.chroma_canvas, self.contrast_canvas, self.curves_canvas, self.pitch_canvas]
    def current_view_name(self):
        return self.tabs.tabText(self.tabs.currentIndex())
    def current_canvas(self):
        return self.tabs.currentWidget()
    def build_layout(self):
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(LEFT_PANEL_WIDTH)
        sidebar.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        playback_group = QGroupBox("Playback")
        playback_layout = QVBoxLayout()
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.open_button)
        button_layout.addWidget(self.play_button)
        button_layout.addWidget(self.pause_button)
        button_layout.addWidget(self.stop_button)
        position_layout = QHBoxLayout()
        position_layout.addWidget(QLabel("Position"))
        position_layout.addWidget(self.position_slider, stretch=1)
        position_layout.addWidget(self.time_label)
        volume_layout = QHBoxLayout()
        volume_layout.addWidget(QLabel("Volume"))
        volume_layout.addWidget(self.volume_slider)
        playback_layout.addLayout(button_layout)
        playback_layout.addLayout(position_layout)
        playback_layout.addLayout(volume_layout)
        playback_group.setLayout(playback_layout)
        analysis_group = QGroupBox("Analysis / Saving")
        analysis_layout = QFormLayout()
        analysis_layout.addRow("Max analysis length", self.max_seconds_spin)
        analysis_layout.addRow("Status", self.status_label)
        analysis_layout.addRow("Saving", self.save_label)
        analysis_layout.addRow("Progress", self.progress_bar)
        analysis_group.setLayout(analysis_layout)
        sidebar_layout = QVBoxLayout()
        sidebar_layout.setContentsMargins(10, 10, 10, 10)
        sidebar_layout.addWidget(playback_group)
        sidebar_layout.addWidget(analysis_group)
        sidebar_layout.addWidget(QLabel("Important printed information"))
        sidebar_layout.addWidget(self.info_box, stretch=1)
        sidebar.setLayout(sidebar_layout)
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFixedWidth(LEFT_PANEL_WIDTH + 18)
        sidebar_scroll.setWidget(sidebar)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.addWidget(self.tabs)
        right_panel.setLayout(right_layout)
        right_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        main_widget = QWidget()
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addWidget(sidebar_scroll)
        main_layout.addWidget(right_panel, stretch=1)
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)
    def connect_signals(self):
        self.open_button.clicked.connect(self.open_audio_file)
        self.play_button.clicked.connect(self.media_player.play)
        self.pause_button.clicked.connect(self.media_player.pause)
        self.stop_button.clicked.connect(self.media_player.stop)
        self.volume_slider.valueChanged.connect(self.change_volume)
        self.position_slider.sliderMoved.connect(self.media_player.setPosition)
        self.media_player.positionChanged.connect(self.update_position)
        self.media_player.durationChanged.connect(self.update_duration)
        self.media_player.errorOccurred.connect(self.handle_player_error)
        self.tabs.currentChanged.connect(self.force_local_refresh)
        self.live_timer.timeout.connect(self.request_local_feature_if_needed)
    def apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {background-color: #1f1f1f;color: #eeeeee;font-size: 14px;}
            #sidebar {background-color: #202020;border-right: 1px solid #444444;}
            QPushButton {background-color: #333333;border: 1px solid #555555;padding: 8px 10px;border-radius: 6px;}
            QPushButton:hover {background-color: #444444;}
            QPushButton:disabled {color: #777777;background-color: #252525;}
            QTextEdit, QSpinBox {background-color: #151515;color: #eeeeee;border: 1px solid #555555;border-radius: 5px;padding: 4px;}
            QGroupBox {border: 1px solid #555555;border-radius: 6px;margin-top: 10px;padding: 10px;}
            QGroupBox::title {subcontrol-origin: margin;left: 10px;padding: 0 4px;}
            QTabWidget::pane {border: 1px solid #555555;}
            QTabBar::tab {background-color: #2b2b2b;padding: 8px 12px;border: 1px solid #555555;}
            QTabBar::tab:selected {background-color: #444444;}
            QSlider::groove:horizontal {height: 6px;background: #555555;border-radius: 3px;}
            QSlider::handle:horizontal {background: #dddddd;width: 14px;margin: -5px 0;border-radius: 7px;}
            QProgressBar {border: 1px solid #555555;border-radius: 5px;text-align: center;}
            QScrollArea {border: none;}
        """)
    def open_audio_file(self):
        if self.basic_analysis_thread is not None and self.basic_analysis_thread.isRunning():
            QMessageBox.information(self, "Analysis running", "Current analysis is still running.")
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "Open audio file", "", "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a *.aac);;All Files (*)")
        if not file_path:
            return
        self.stop_local_feature_thread()
        self.global_result = None
        self.current_file_path = file_path
        self.media_player.setSource(QUrl.fromLocalFile(file_path))
        self.initialize_empty_plots()
        self.info_box.setText(f"Selected file:\n{file_path}\n\nBasic analysis is running...")
        self.status_label.setText("Starting basic analysis...")
        self.save_label.setText("Auto-save: waiting.")
        self.start_basic_analysis(file_path)
    def start_basic_analysis(self, file_path):
        self.open_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.basic_analysis_thread = QThread(self)
        self.basic_analysis_worker = BasicAnalysisWorker(file_path, self.max_seconds_spin.value())
        self.basic_analysis_worker.moveToThread(self.basic_analysis_thread)
        self.basic_analysis_thread.started.connect(self.basic_analysis_worker.run)
        self.basic_analysis_worker.status.connect(self.status_label.setText)
        self.basic_analysis_worker.finished.connect(self.handle_basic_analysis_finished)
        self.basic_analysis_worker.failed.connect(self.handle_basic_analysis_failed)
        self.basic_analysis_worker.finished.connect(self.basic_analysis_thread.quit)
        self.basic_analysis_worker.failed.connect(self.basic_analysis_thread.quit)
        self.basic_analysis_thread.finished.connect(self.basic_analysis_worker.deleteLater)
        self.basic_analysis_thread.finished.connect(self.basic_analysis_thread.deleteLater)
        self.basic_analysis_thread.finished.connect(self.cleanup_basic_analysis_thread)
        self.basic_analysis_thread.start()
    def cleanup_basic_analysis_thread(self):
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.open_button.setEnabled(True)
        self.basic_analysis_thread = None
        self.basic_analysis_worker = None
    def handle_basic_analysis_finished(self, result):
        self.global_result = result
        self.info_box.setText(result["summary_text"])
        self.status_label.setText("Basic analysis complete. Local realtime worker started.")
        self.start_local_feature_thread(result)
        self.start_save_thread(result)
        self.live_timer.start()
        self.force_local_refresh()
    def handle_basic_analysis_failed(self, error_text):
        self.status_label.setText("Basic analysis failed.")
        self.info_box.setText(error_text)
        print(error_text)
        QMessageBox.critical(self, "Analysis failed", error_text)
    def start_local_feature_thread(self, result):
        self.local_feature_thread = QThread(self)
        self.local_feature_worker = LocalFeatureWorker(result["audio_data"], result["sample_rate"])
        self.local_feature_worker.moveToThread(self.local_feature_thread)
        self.local_feature_request.connect(self.local_feature_worker.compute)
        self.local_feature_worker.finished.connect(self.handle_local_feature_finished)
        self.local_feature_worker.failed.connect(self.handle_local_feature_failed)
        self.local_feature_thread.start()
    def stop_local_feature_thread(self):
        self.live_timer.stop()
        if self.local_feature_thread is not None and self.local_feature_thread.isRunning():
            try:
                self.local_feature_request.disconnect()
            except Exception:
                pass
            self.local_feature_thread.quit()
            self.local_feature_thread.wait(1200)
        self.local_feature_thread = None
        self.local_feature_worker = None
        self.local_feature_busy = False
    def request_local_feature_if_needed(self):
        if self.global_result is None or self.local_feature_busy:
            return
        current_seconds = self.media_player.position() / 1000
        view_name = self.current_view_name()
        if view_name == self.last_requested_view and abs(current_seconds - self.last_requested_second) < 0.20:
            return
        self.last_requested_view = view_name
        self.last_requested_second = current_seconds
        self.local_feature_busy = True
        self.local_feature_request.emit(current_seconds, view_name)
    def force_local_refresh(self):
        self.last_requested_view = None
        self.last_requested_second = -999.0
        self.request_local_feature_if_needed()
    def handle_local_feature_finished(self, payload):
        self.local_feature_busy = False
        if payload.get("view_name") != self.current_view_name():
            return
        canvas = self.current_canvas()
        if isinstance(canvas, PlotCanvas):
            canvas.render_payload(payload)
    def handle_local_feature_failed(self, error_text):
        self.local_feature_busy = False
        print(error_text)
    def start_save_thread(self, result):
        if self.save_thread is not None and self.save_thread.isRunning():
            self.save_label.setText("Auto-save: previous save still running.")
            return
        output_root = Path.home() / "Documents" / "audio_analysis_outputs"
        self.save_thread = QThread(self)
        self.save_worker = SaveWorker(result, output_root)
        self.save_worker.moveToThread(self.save_thread)
        self.save_thread.started.connect(self.save_worker.run)
        self.save_worker.status.connect(self.save_label.setText)
        self.save_worker.finished.connect(self.handle_save_finished)
        self.save_worker.failed.connect(self.handle_save_failed)
        self.save_worker.finished.connect(self.save_thread.quit)
        self.save_worker.failed.connect(self.save_thread.quit)
        self.save_thread.finished.connect(self.save_worker.deleteLater)
        self.save_thread.finished.connect(self.save_thread.deleteLater)
        self.save_thread.finished.connect(self.cleanup_save_thread)
        self.save_thread.start()
    def cleanup_save_thread(self):
        self.save_thread = None
        self.save_worker = None
    def handle_save_finished(self, output_dir):
        message = f"Auto-save complete: {output_dir}"
        self.save_label.setText(message)
        print(message)
        if self.global_result is not None:
            self.info_box.setText(build_global_report(self.global_result["report"]))
    def handle_save_failed(self, error_text):
        self.save_label.setText("Auto-save failed.")
        self.info_box.append("\n\nAUTO-SAVE ERROR:\n" + error_text)
        print(error_text)
    def change_volume(self, value):
        self.audio_output.setVolume(value / 100)
    def update_position(self, position):
        self.position_slider.blockSignals(True)
        self.position_slider.setValue(position)
        self.position_slider.blockSignals(False)
        self.time_label.setText(f"{milliseconds_to_time_text(position)} / {milliseconds_to_time_text(self.media_duration)}")
    def update_duration(self, duration):
        self.media_duration = duration
        self.position_slider.setRange(0, duration)
        self.time_label.setText(f"00:00 / {milliseconds_to_time_text(duration)}")
    def handle_player_error(self, error, error_string):
        if error_string:
            self.status_label.setText(f"Playback error: {error_string}")
            print(f"Playback error: {error_string}")
    def closeEvent(self, event):
        self.live_timer.stop()
        self.stop_local_feature_thread()
        if self.basic_analysis_thread is not None and self.basic_analysis_thread.isRunning():
            self.basic_analysis_thread.quit()
            self.basic_analysis_thread.wait(1500)
        if self.save_thread is not None and self.save_thread.isRunning():
            self.save_thread.quit()
            self.save_thread.wait(1500)
        event.accept()
def main():
    app = QApplication(sys.argv)
    window = AudioAnalyzerWindow()
    window.show()
    sys.exit(app.exec())
if __name__ == "__main__":
    main()
