"""
PyQt6 Librosa Audio Analyzer – Local Real-Time Version
Purpose: Open an audio file, play, pause, and stop playback, analyze audio in background threads, display local real-time Waveform, FFT Spectrum, Mel Spectrogram, MFCC, Chroma, Spectral Contrast, Feature Curves, and Pitch around the current playback position, and automatically save complete analysis results to `Documents/audio_analysis_outputs`.
Thread Architecture: `BasicAnalysisWorker` loads the audio, computes the SHA-256 file hash, reads metadata, and extracts lightweight global features. `LocalFeatureWorker` computes real-time local features around the current playback position, avoiding the need to continuously render full-song feature matrices in the GUI. `SaveWorker` generates and saves the complete analysis outputs, including TXT, JSON, NPZ, and PNG files, preventing export and full reanalysis from blocking the user interface.
Audio Concepts: Waveform represents the signal amplitude in the time domain. FFT Spectrum shows the distribution of frequency components within the current analysis window. Mel Spectrogram uses the perceptually motivated Mel frequency scale to visualize how spectral energy evolves over time and across frequency bands, but it is not a musical score. MFCC (Mel-Frequency Cepstral Coefficients) describes the Mel spectral envelope and timbral characteristics of a signal, and is widely used in speech recognition, music information retrieval, audio classification, speaker recognition, and similarity analysis; it does not directly represent lyrics, emotion, or absolute pitch. Chroma projects spectral energy onto the 12 pitch classes and is useful for analyzing harmonic content, chord progression, and key tendencies. Spectral Contrast measures the difference between spectral peaks and valleys across frequency bands and provides information about spectral texture and timbral richness. RMS (Root Mean Square) is a short-time energy descriptor commonly used as an approximation of signal loudness. Zero Crossing Rate measures how frequently the waveform crosses the zero-amplitude axis and is useful for characterizing noisy, percussive, or high-frequency signals. Spectral Centroid is commonly interpreted as a descriptor of perceived spectral brightness. Spectral Bandwidth measures the spread of spectral energy around the centroid. Spectral Rolloff estimates the frequency below which a specified percentage of the total spectral energy is contained. YIN Pitch estimates the fundamental frequency and may become unstable for polyphonic, noisy, or highly complex audio. Tempo and Beat are estimated rhythmic descriptors and should be interpreted as approximations rather than absolute ground truth.
Dependencies: `pip install PyQt6 librosa soundfile numpy matplotlib`
"""

import hashlib
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, iirnotch

from PyQt6.QtCore import QObject, QThread, QUrl, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QProgressBar, QSlider, QTextEdit, QVBoxLayout, QWidget
)


# ------------------------- Data structure: processing settings -------------------------

@dataclass
class ProcessingSettings:
    input_path: str
    output_path: str
    enable_denoise: bool
    denoise_strength: float
    stationary_noise: bool
    enable_highpass: bool
    highpass_hz: float
    enable_lowpass: bool
    lowpass_hz: float
    enable_notch: bool
    notch_hz: float
    enable_de_mud: bool
    de_mud_db: float
    enable_presence: bool
    presence_db: float
    enable_air: bool
    air_db: float
    enable_de_esser: bool
    de_esser_db: float
    enable_clarity_repair: bool
    clarity_amount: float
    enable_pitch_shift: bool
    pitch_steps: float
    enable_time_stretch: bool
    stretch_rate: float
    enable_compressor: bool
    compressor_threshold_db: float
    compressor_ratio: float
    enable_normalize: bool
    normalize_peak: float


# ------------------------- General helpers: files, arrays, and logging -------------------------

def make_output_path(input_path):
    input_file = Path(input_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(input_file.with_name(f"{input_file.stem}_{timestamp}_modified.wav"))


def calculate_sha256(file_path, chunk_size=1024 * 1024):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as file_object:
        while True:
            chunk = file_object.read(chunk_size)
            if not chunk:
                break
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def audio_to_channels_first(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio.reshape(1, -1)
    return audio


def channels_first_to_soundfile(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    if audio.shape[0] == 1:
        return audio[0]
    return audio.T


def apply_per_channel(audio, processor):
    audio = audio_to_channels_first(audio)
    output = np.zeros_like(audio, dtype=np.float32)
    for channel_index in range(audio.shape[0]):
        output[channel_index] = processor(audio[channel_index]).astype(np.float32)
    return output


def db_to_gain(db_value):
    return float(10 ** (db_value / 20.0))


def clip_audio(audio):
    return np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)


def peak_normalize(audio, target_peak=0.95):
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-9:
        return audio
    return (audio / peak * float(target_peak)).astype(np.float32)


def emit_log(message, status_signal=None):
    print(message)
    if status_signal is not None:
        status_signal.emit(message)


# ------------------------- Core algorithms: basic filters -------------------------

def butter_filter(audio, sample_rate, cutoff_hz, filter_type, order=4):
    nyquist = sample_rate / 2.0
    cutoff = max(1.0, min(float(cutoff_hz), nyquist - 1.0))
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype=filter_type)
    return apply_per_channel(audio, lambda channel: filtfilt(b, a, channel))


def notch_filter(audio, sample_rate, notch_hz, quality=35.0):
    nyquist = sample_rate / 2.0
    notch_hz = max(1.0, min(float(notch_hz), nyquist - 1.0))
    b, a = iirnotch(w0=notch_hz, Q=quality, fs=sample_rate)
    return apply_per_channel(audio, lambda channel: filtfilt(b, a, channel))


# ------------------------- Core algorithms: EQ, de-mud, and air enhancement -------------------------

def peaking_eq(audio, sample_rate, center_hz, gain_db, q=1.0):
    center_hz = max(20.0, min(float(center_hz), sample_rate / 2.0 - 100.0))
    gain_db = float(gain_db)
    q = max(0.1, float(q))
    a_value = 10 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * center_hz / sample_rate
    alpha = np.sin(omega) / (2.0 * q)
    cos_omega = np.cos(omega)
    b0 = 1.0 + alpha * a_value
    b1 = -2.0 * cos_omega
    b2 = 1.0 - alpha * a_value
    a0 = 1.0 + alpha / a_value
    a1 = -2.0 * cos_omega
    a2 = 1.0 - alpha / a_value
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return apply_per_channel(audio, lambda channel: filtfilt(b, a, channel))


def high_shelf_eq(audio, sample_rate, shelf_hz, gain_db, slope=0.7):
    shelf_hz = max(100.0, min(float(shelf_hz), sample_rate / 2.0 - 100.0))
    gain_db = float(gain_db)
    slope = max(0.1, float(slope))
    a_value = 10 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * shelf_hz / sample_rate
    sin_omega = np.sin(omega)
    cos_omega = np.cos(omega)
    alpha = sin_omega / 2.0 * np.sqrt((a_value + 1.0 / a_value) * (1.0 / slope - 1.0) + 2.0)
    sqrt_a = np.sqrt(a_value)
    b0 = a_value * ((a_value + 1.0) + (a_value - 1.0) * cos_omega + 2.0 * sqrt_a * alpha)
    b1 = -2.0 * a_value * ((a_value - 1.0) + (a_value + 1.0) * cos_omega)
    b2 = a_value * ((a_value + 1.0) + (a_value - 1.0) * cos_omega - 2.0 * sqrt_a * alpha)
    a0 = (a_value + 1.0) - (a_value - 1.0) * cos_omega + 2.0 * sqrt_a * alpha
    a1 = 2.0 * ((a_value - 1.0) - (a_value + 1.0) * cos_omega)
    a2 = (a_value + 1.0) - (a_value - 1.0) * cos_omega - 2.0 * sqrt_a * alpha
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return apply_per_channel(audio, lambda channel: filtfilt(b, a, channel))


def clarity_repair_chain(audio, sample_rate, amount):
    amount = max(0.0, min(float(amount), 1.0))
    if amount <= 0:
        return audio
    audio = peaking_eq(audio, sample_rate, 320.0, gain_db=-4.5 * amount, q=0.9)
    audio = peaking_eq(audio, sample_rate, 3600.0, gain_db=4.0 * amount, q=0.8)
    audio = high_shelf_eq(audio, sample_rate, 8500.0, gain_db=2.5 * amount, slope=0.7)
    return audio


# ------------------------- Core algorithms: denoising, compression, pitch, and speed -------------------------

def spectral_gate_denoise(audio, sample_rate, strength=0.65, stationary=False):
    strength = max(0.0, min(float(strength), 1.0))
    audio = audio_to_channels_first(audio)
    output = np.zeros_like(audio, dtype=np.float32)
    for channel_index in range(audio.shape[0]):
        channel = audio[channel_index]
        noise_len = min(len(channel), int(sample_rate * 0.8))
        noise_clip = channel[:noise_len] if noise_len > 100 else None
        kwargs = {"y": channel, "sr": sample_rate, "stationary": bool(stationary), "prop_decrease": strength}
        if stationary and noise_clip is not None:
            kwargs["y_noise"] = noise_clip
        output[channel_index] = nr.reduce_noise(**kwargs).astype(np.float32)
    return output


def simple_compressor(audio, threshold_db=-18.0, ratio=2.5, makeup_db=2.0):
    audio = np.asarray(audio, dtype=np.float32)
    threshold = db_to_gain(threshold_db)
    ratio = max(1.0, float(ratio))
    makeup = db_to_gain(makeup_db)
    magnitude = np.abs(audio)
    sign = np.sign(audio)
    below = magnitude <= threshold
    compressed = np.empty_like(audio)
    compressed[below] = magnitude[below]
    compressed[~below] = threshold + (magnitude[~below] - threshold) / ratio
    return clip_audio(sign * compressed * makeup)


def pitch_shift_audio(audio, sample_rate, n_steps):
    audio = audio_to_channels_first(audio)
    shifted_channels = []
    for channel in audio:
        shifted = librosa.effects.pitch_shift(y=channel, sr=sample_rate, n_steps=float(n_steps))
        shifted_channels.append(shifted.astype(np.float32))
    min_length = min(len(item) for item in shifted_channels)
    return np.stack([item[:min_length] for item in shifted_channels], axis=0)


def time_stretch_audio(audio, rate):
    audio = audio_to_channels_first(audio)
    stretched_channels = []
    for channel in audio:
        stretched = librosa.effects.time_stretch(y=channel, rate=float(rate))
        stretched_channels.append(stretched.astype(np.float32))
    min_length = min(len(item) for item in stretched_channels)
    return np.stack([item[:min_length] for item in stretched_channels], axis=0)


# ------------------------- Processing chain: apply all selected algorithms in order -------------------------

def process_audio(settings, status_signal=None, progress_signal=None):
    def step(percent, message):
        if progress_signal is not None:
            progress_signal.emit(percent)
        emit_log(message, status_signal)
    step(3, "Loading audio...")
    audio, sample_rate = librosa.load(settings.input_path, sr=None, mono=False)
    audio = audio_to_channels_first(audio)
    duration = audio.shape[-1] / sample_rate
    sha256_value = calculate_sha256(settings.input_path)
    emit_log("=" * 80)
    emit_log("AUDIO ENHANCEMENT REPORT")
    emit_log("=" * 80)
    emit_log(f"Input: {settings.input_path}")
    emit_log(f"Auto output: {settings.output_path}")
    emit_log(f"SHA256: {sha256_value}")
    emit_log(f"Sample rate: {sample_rate} Hz")
    emit_log(f"Channels: {audio.shape[0]}")
    emit_log(f"Duration: {duration:.2f} seconds")
    emit_log(f"Peak before: {np.max(np.abs(audio)):.6f}")
    if settings.enable_denoise:
        step(12, f"Denoise: strength={settings.denoise_strength:.2f}, stationary={settings.stationary_noise}")
        audio = spectral_gate_denoise(audio, sample_rate, settings.denoise_strength, settings.stationary_noise)
    if settings.enable_highpass:
        step(22, f"High-pass: {settings.highpass_hz:.1f} Hz")
        audio = butter_filter(audio, sample_rate, settings.highpass_hz, "highpass")
    if settings.enable_lowpass:
        step(30, f"Low-pass: {settings.lowpass_hz:.1f} Hz")
        audio = butter_filter(audio, sample_rate, settings.lowpass_hz, "lowpass")
    if settings.enable_notch:
        step(38, f"Notch hum removal: {settings.notch_hz:.1f} Hz")
        audio = notch_filter(audio, sample_rate, settings.notch_hz)
    if settings.enable_de_mud:
        step(46, f"De-mud EQ: 320 Hz, {settings.de_mud_db:.1f} dB")
        audio = peaking_eq(audio, sample_rate, 320.0, settings.de_mud_db, q=0.9)
    if settings.enable_presence:
        step(54, f"Presence EQ: 3500 Hz, {settings.presence_db:.1f} dB")
        audio = peaking_eq(audio, sample_rate, 3500.0, settings.presence_db, q=0.8)
    if settings.enable_air:
        step(60, f"Air high-shelf: 8500 Hz, {settings.air_db:.1f} dB")
        audio = high_shelf_eq(audio, sample_rate, 8500.0, settings.air_db, slope=0.7)
    if settings.enable_de_esser:
        step(66, f"De-esser EQ: 7000 Hz, {settings.de_esser_db:.1f} dB")
        audio = peaking_eq(audio, sample_rate, 7000.0, settings.de_esser_db, q=2.0)
    if settings.enable_clarity_repair:
        step(72, f"Clarity repair chain: amount={settings.clarity_amount:.2f}")
        audio = clarity_repair_chain(audio, sample_rate, settings.clarity_amount)
    if settings.enable_pitch_shift and abs(settings.pitch_steps) > 1e-6:
        step(80, f"Pitch shift: {settings.pitch_steps:.2f} semitones")
        audio = pitch_shift_audio(audio, sample_rate, settings.pitch_steps)
    if settings.enable_time_stretch and abs(settings.stretch_rate - 1.0) > 1e-6:
        step(86, f"Time stretch: rate={settings.stretch_rate:.3f}")
        audio = time_stretch_audio(audio, settings.stretch_rate)
    if settings.enable_compressor:
        step(91, f"Compressor: threshold={settings.compressor_threshold_db:.1f} dB, ratio={settings.compressor_ratio:.2f}")
        audio = simple_compressor(audio, settings.compressor_threshold_db, settings.compressor_ratio, makeup_db=2.0)
    if settings.enable_normalize:
        step(95, f"Peak normalize: target={settings.normalize_peak:.2f}")
        audio = peak_normalize(audio, settings.normalize_peak)
    audio = clip_audio(audio)
    Path(settings.output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(settings.output_path, channels_first_to_soundfile(audio), sample_rate)
    step(100, "Processing complete.")
    emit_log(f"Peak after: {np.max(np.abs(audio)):.6f}")
    emit_log(f"Saved: {settings.output_path}")
    return settings.output_path


# ------------------------- QThread worker: keep the GUI responsive -------------------------

class AudioProcessWorker(QObject):
    finished = pyqtSignal(str)
    failed = pyqtSignal(str)
    status = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    @pyqtSlot()
    def run(self):
        try:
            output_path = process_audio(self.settings, self.status, self.progress)
            self.finished.emit(output_path)
        except Exception:
            self.failed.emit(traceback.format_exc())


# ------------------------- Main GUI window: widgets, parameters, playback, and workers -------------------------

class AudioEnhancerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Orange Audio Enhancer V2")
        self.resize(1080, 800)
        self.thread = None
        self.worker = None
        self.input_path = ""
        self.output_path = ""
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.audio_output.setVolume(0.75)
        self.build_widgets()
        self.build_layout()
        self.connect_signals()
        self.apply_orange_theme()
        self.apply_preset("Music clarity")

    def build_widgets(self):
        self.input_edit = QLineEdit()
        self.output_edit = QLineEdit()
        self.input_edit.setReadOnly(True)
        self.output_edit.setReadOnly(True)
        self.open_button = QPushButton("Open Audio")
        self.start_button = QPushButton("Start Processing")
        self.play_input_button = QPushButton("Play Input")
        self.play_output_button = QPushButton("Play Output")
        self.open_folder_button = QPushButton("Open Output Folder")
        self.stop_button = QPushButton("Stop Preview")
        self.progress_bar = QProgressBar()
        self.status_label = QLabel("Ready.")
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.guide_box = QTextEdit()
        self.guide_box.setReadOnly(True)
        self.guide_box.setPlainText(self.parameter_guide_text())
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["Music clarity", "Voice cleanup", "Strong denoise", "Light touch", "Manual"])
        self.auto_start_check = QCheckBox("Auto start after opening file")
        self.enable_denoise = QCheckBox("Denoise")
        self.denoise_strength = self.make_spin(0.0, 1.0, 0.60, 0.05)
        self.stationary_noise = QCheckBox("Stationary noise from beginning")
        self.enable_highpass = QCheckBox("High-pass rumble removal")
        self.highpass_hz = self.make_spin(20.0, 400.0, 80.0, 5.0)
        self.enable_lowpass = QCheckBox("Low-pass hiss reduction")
        self.lowpass_hz = self.make_spin(1000.0, 22000.0, 16000.0, 500.0)
        self.enable_notch = QCheckBox("Notch hum removal")
        self.notch_hz = self.make_spin(40.0, 400.0, 50.0, 1.0)
        self.hum_combo = QComboBox()
        self.hum_combo.addItems(["50 Hz", "60 Hz"])
        self.enable_de_mud = QCheckBox("De-mud low-mid cut")
        self.de_mud_db = self.make_spin(-12.0, 0.0, -3.0, 0.5)
        self.enable_presence = QCheckBox("Presence boost")
        self.presence_db = self.make_spin(-6.0, 8.0, 2.5, 0.5)
        self.enable_air = QCheckBox("Air high-shelf")
        self.air_db = self.make_spin(-6.0, 8.0, 1.5, 0.5)
        self.enable_de_esser = QCheckBox("De-esser harshness cut")
        self.de_esser_db = self.make_spin(-10.0, 0.0, -2.5, 0.5)
        self.enable_clarity_repair = QCheckBox("Muffled clarity repair")
        self.clarity_amount = self.make_spin(0.0, 1.0, 0.45, 0.05)
        self.enable_pitch_shift = QCheckBox("Pitch shift")
        self.pitch_steps = self.make_spin(-12.0, 12.0, 0.0, 0.5)
        self.enable_time_stretch = QCheckBox("Time stretch")
        self.stretch_rate = self.make_spin(0.50, 2.00, 1.00, 0.05)
        self.enable_compressor = QCheckBox("Simple compressor")
        self.compressor_threshold = self.make_spin(-40.0, -3.0, -18.0, 1.0)
        self.compressor_ratio = self.make_spin(1.0, 10.0, 2.5, 0.25)
        self.enable_normalize = QCheckBox("Peak normalize")
        self.normalize_peak = self.make_spin(0.1, 1.0, 0.95, 0.01)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(75)

    def make_spin(self, minimum, maximum, value, step):
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setSingleStep(step)
        spin.setDecimals(3 if step < 0.1 else 1)
        return spin

    def build_layout(self):
        root = QWidget()
        main_layout = QVBoxLayout(root)
        file_group = QGroupBox("Files: output path is generated automatically")
        file_layout = QGridLayout(file_group)
        file_layout.addWidget(QLabel("Input"), 0, 0)
        file_layout.addWidget(self.input_edit, 0, 1)
        file_layout.addWidget(self.open_button, 0, 2)
        file_layout.addWidget(QLabel("Auto output"), 1, 0)
        file_layout.addWidget(self.output_edit, 1, 1, 1, 2)
        preset_group = QGroupBox("Automation")
        preset_layout = QFormLayout(preset_group)
        preset_layout.addRow("Preset", self.preset_combo)
        preset_layout.addRow(self.auto_start_check)
        noise_group = QGroupBox("Denoise / Filters")
        noise_layout = QFormLayout(noise_group)
        noise_layout.addRow(self.enable_denoise, self.denoise_strength)
        noise_layout.addRow(self.stationary_noise)
        noise_layout.addRow(self.enable_highpass, self.highpass_hz)
        noise_layout.addRow(self.enable_lowpass, self.lowpass_hz)
        notch_row = QHBoxLayout()
        notch_row.addWidget(self.notch_hz)
        notch_row.addWidget(self.hum_combo)
        noise_layout.addRow(self.enable_notch, notch_row)
        tone_group = QGroupBox("Repair / Clarity")
        tone_layout = QFormLayout(tone_group)
        tone_layout.addRow(self.enable_de_mud, self.de_mud_db)
        tone_layout.addRow(self.enable_presence, self.presence_db)
        tone_layout.addRow(self.enable_air, self.air_db)
        tone_layout.addRow(self.enable_de_esser, self.de_esser_db)
        tone_layout.addRow(self.enable_clarity_repair, self.clarity_amount)
        dynamics_group = QGroupBox("Pitch / Speed / Dynamics")
        dynamics_layout = QFormLayout(dynamics_group)
        dynamics_layout.addRow(self.enable_pitch_shift, self.pitch_steps)
        dynamics_layout.addRow(self.enable_time_stretch, self.stretch_rate)
        dynamics_layout.addRow(self.enable_compressor, self.compressor_threshold)
        dynamics_layout.addRow(QLabel("Compressor ratio"), self.compressor_ratio)
        dynamics_layout.addRow(self.enable_normalize, self.normalize_peak)
        controls_frame = QFrame()
        controls_layout = QHBoxLayout(controls_frame)
        controls_layout.addWidget(self.start_button)
        controls_layout.addWidget(self.play_input_button)
        controls_layout.addWidget(self.play_output_button)
        controls_layout.addWidget(self.open_folder_button)
        controls_layout.addWidget(self.stop_button)
        controls_layout.addWidget(QLabel("Volume"))
        controls_layout.addWidget(self.volume_slider)
        option_layout = QHBoxLayout()
        left_option_layout = QVBoxLayout()
        left_option_layout.addWidget(preset_group)
        left_option_layout.addWidget(noise_group)
        option_layout.addLayout(left_option_layout)
        option_layout.addWidget(tone_group)
        option_layout.addWidget(dynamics_group)
        bottom_layout = QHBoxLayout()
        log_group = QGroupBox("Log / important information")
        log_layout = QVBoxLayout(log_group)
        log_layout.addWidget(self.log_box)
        guide_group = QGroupBox("Parameter guide")
        guide_layout = QVBoxLayout(guide_group)
        guide_layout.addWidget(self.guide_box)
        bottom_layout.addWidget(log_group, stretch=2)
        bottom_layout.addWidget(guide_group, stretch=1)
        main_layout.addWidget(file_group)
        main_layout.addLayout(option_layout)
        main_layout.addWidget(controls_frame)
        main_layout.addWidget(self.progress_bar)
        main_layout.addWidget(self.status_label)
        main_layout.addLayout(bottom_layout, stretch=1)
        self.setCentralWidget(root)

    def connect_signals(self):
        self.open_button.clicked.connect(self.open_audio)
        self.start_button.clicked.connect(self.start_processing)
        self.play_input_button.clicked.connect(lambda: self.play_path(self.input_path))
        self.play_output_button.clicked.connect(lambda: self.play_path(self.output_path))
        self.open_folder_button.clicked.connect(self.open_output_folder)
        self.stop_button.clicked.connect(self.player.stop)
        self.volume_slider.valueChanged.connect(lambda value: self.audio_output.setVolume(value / 100.0))
        self.hum_combo.currentTextChanged.connect(self.update_hum_frequency)
        self.preset_combo.currentTextChanged.connect(self.apply_preset)

    def parameter_guide_text(self):
        return (
            "Denoise: 0.4-0.7 is usually safe; too high may create watery artifacts.\n"
            "Stationary noise: use when the beginning contains stable noise such as fan or hum.\n"
            "High-pass: 60-100 Hz for speech/music rumble removal; too high makes bass thin.\n"
            "Low-pass: reduces hiss; 12-18 kHz is mild for music, lower values sound dull.\n"
            "Notch: 50 Hz or 60 Hz for electrical hum.\n"
            "De-mud: negative dB around 320 Hz reduces muddiness.\n"
            "Presence: +1 to +4 dB around 3.5 kHz improves clarity; too much is harsh.\n"
            "Air: +1 to +3 dB above 8.5 kHz adds brightness but can reveal noise.\n"
            "De-esser: negative dB around 7 kHz reduces sharp S/T sounds.\n"
            "Clarity repair: combined de-mud + presence + air. It improves perceived clarity, not lost data.\n"
            "Compressor: reduces dynamic range; useful for speech loudness consistency.\n"
            "Normalize: sets final peak level to avoid very quiet output."
        )

    def apply_orange_theme(self):
        self.setStyleSheet("""
        QMainWindow, QWidget { background-color: #1a0a00; color: #fff000; font-size: 14px; }
        QGroupBox { background-color: #200c00; border: 1px solid #aa4500; border-radius: 6px; margin-top: 10px; padding: 10px; color: #ffd000; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #ffb000; }
        QPushButton { background-color: #662000; color: #fff000; border: 1px solid #ff7000; padding: 8px 10px; border-radius: 6px; }
        QPushButton:hover { background-color: #993000; border: 1px solid #ffaa00; }
        QPushButton:disabled { background-color: #331000; color: #887000; border: 1px solid #663000; }
        QLineEdit, QTextEdit, QDoubleSpinBox, QComboBox { background-color: #2a0f00; color: #fff000; border: 1px solid #aa4500; border-radius: 5px; padding: 4px; selection-background-color: #994000; selection-color: #ffff00; }
        QCheckBox { color: #ffd000; spacing: 6px; }
        QLabel { color: #fff000; }
        QProgressBar { background-color: #2a0f00; color: #fff000; border: 1px solid #aa4500; border-radius: 5px; text-align: center; }
        QProgressBar::chunk { background-color: #ff7700; border-radius: 4px; }
        QSlider::groove:horizontal { height: 6px; background: #552000; border-radius: 3px; }
        QSlider::handle:horizontal { background: #ffaa00; width: 14px; margin: -5px 0; border-radius: 7px; }
        """)

    def apply_preset(self, preset_name):
        if preset_name == "Manual":
            return
        self.enable_pitch_shift.setChecked(False)
        self.enable_time_stretch.setChecked(False)
        self.pitch_steps.setValue(0.0)
        self.stretch_rate.setValue(1.0)
        self.enable_normalize.setChecked(True)
        self.normalize_peak.setValue(0.95)
        if preset_name == "Music clarity":
            self.enable_denoise.setChecked(True)
            self.denoise_strength.setValue(0.45)
            self.stationary_noise.setChecked(False)
            self.enable_highpass.setChecked(True)
            self.highpass_hz.setValue(45.0)
            self.enable_lowpass.setChecked(False)
            self.enable_notch.setChecked(False)
            self.enable_de_mud.setChecked(True)
            self.de_mud_db.setValue(-2.0)
            self.enable_presence.setChecked(True)
            self.presence_db.setValue(2.0)
            self.enable_air.setChecked(True)
            self.air_db.setValue(1.5)
            self.enable_de_esser.setChecked(False)
            self.enable_clarity_repair.setChecked(True)
            self.clarity_amount.setValue(0.35)
            self.enable_compressor.setChecked(False)
        elif preset_name == "Voice cleanup":
            self.enable_denoise.setChecked(True)
            self.denoise_strength.setValue(0.65)
            self.stationary_noise.setChecked(True)
            self.enable_highpass.setChecked(True)
            self.highpass_hz.setValue(85.0)
            self.enable_lowpass.setChecked(True)
            self.lowpass_hz.setValue(14000.0)
            self.enable_notch.setChecked(False)
            self.enable_de_mud.setChecked(True)
            self.de_mud_db.setValue(-4.0)
            self.enable_presence.setChecked(True)
            self.presence_db.setValue(3.0)
            self.enable_air.setChecked(False)
            self.enable_de_esser.setChecked(True)
            self.de_esser_db.setValue(-3.0)
            self.enable_clarity_repair.setChecked(True)
            self.clarity_amount.setValue(0.55)
            self.enable_compressor.setChecked(True)
            self.compressor_threshold.setValue(-18.0)
            self.compressor_ratio.setValue(2.5)
        elif preset_name == "Strong denoise":
            self.enable_denoise.setChecked(True)
            self.denoise_strength.setValue(0.82)
            self.stationary_noise.setChecked(True)
            self.enable_highpass.setChecked(True)
            self.highpass_hz.setValue(90.0)
            self.enable_lowpass.setChecked(True)
            self.lowpass_hz.setValue(12000.0)
            self.enable_notch.setChecked(True)
            self.enable_de_mud.setChecked(True)
            self.de_mud_db.setValue(-4.5)
            self.enable_presence.setChecked(True)
            self.presence_db.setValue(2.0)
            self.enable_air.setChecked(False)
            self.enable_de_esser.setChecked(True)
            self.de_esser_db.setValue(-4.0)
            self.enable_clarity_repair.setChecked(True)
            self.clarity_amount.setValue(0.45)
            self.enable_compressor.setChecked(True)
        elif preset_name == "Light touch":
            self.enable_denoise.setChecked(True)
            self.denoise_strength.setValue(0.30)
            self.stationary_noise.setChecked(False)
            self.enable_highpass.setChecked(True)
            self.highpass_hz.setValue(40.0)
            self.enable_lowpass.setChecked(False)
            self.enable_notch.setChecked(False)
            self.enable_de_mud.setChecked(True)
            self.de_mud_db.setValue(-1.0)
            self.enable_presence.setChecked(True)
            self.presence_db.setValue(1.0)
            self.enable_air.setChecked(True)
            self.air_db.setValue(0.8)
            self.enable_de_esser.setChecked(False)
            self.enable_clarity_repair.setChecked(False)
            self.enable_compressor.setChecked(False)

    def update_hum_frequency(self, text):
        self.notch_hz.setValue(60.0 if "60" in text else 50.0)

    def log(self, message):
        print(message)
        self.log_box.append(message)
        self.status_label.setText(message)

    def open_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open audio with Windows Explorer", "", "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a *.aac);;All Files (*)")
        if not file_path:
            return
        self.input_path = file_path
        self.output_path = make_output_path(file_path)
        self.input_edit.setText(self.input_path)
        self.output_edit.setText(self.output_path)
        self.log(f"Input selected: {self.input_path}")
        self.log(f"Auto output: {self.output_path}")
        if self.auto_start_check.isChecked():
            self.start_processing()

    def collect_settings(self):
        if not self.input_path:
            raise ValueError("Please open an audio file first.")
        if not self.output_path:
            self.output_path = make_output_path(self.input_path)
            self.output_edit.setText(self.output_path)
        return ProcessingSettings(
            input_path=self.input_path,
            output_path=self.output_path,
            enable_denoise=self.enable_denoise.isChecked(),
            denoise_strength=self.denoise_strength.value(),
            stationary_noise=self.stationary_noise.isChecked(),
            enable_highpass=self.enable_highpass.isChecked(),
            highpass_hz=self.highpass_hz.value(),
            enable_lowpass=self.enable_lowpass.isChecked(),
            lowpass_hz=self.lowpass_hz.value(),
            enable_notch=self.enable_notch.isChecked(),
            notch_hz=self.notch_hz.value(),
            enable_de_mud=self.enable_de_mud.isChecked(),
            de_mud_db=self.de_mud_db.value(),
            enable_presence=self.enable_presence.isChecked(),
            presence_db=self.presence_db.value(),
            enable_air=self.enable_air.isChecked(),
            air_db=self.air_db.value(),
            enable_de_esser=self.enable_de_esser.isChecked(),
            de_esser_db=self.de_esser_db.value(),
            enable_clarity_repair=self.enable_clarity_repair.isChecked(),
            clarity_amount=self.clarity_amount.value(),
            enable_pitch_shift=self.enable_pitch_shift.isChecked(),
            pitch_steps=self.pitch_steps.value(),
            enable_time_stretch=self.enable_time_stretch.isChecked(),
            stretch_rate=self.stretch_rate.value(),
            enable_compressor=self.enable_compressor.isChecked(),
            compressor_threshold_db=self.compressor_threshold.value(),
            compressor_ratio=self.compressor_ratio.value(),
            enable_normalize=self.enable_normalize.isChecked(),
            normalize_peak=self.normalize_peak.value()
        )

    def start_processing(self):
        if self.thread is not None and self.thread.isRunning():
            QMessageBox.information(self, "Busy", "Processing is already running.")
            return
        try:
            settings = self.collect_settings()
        except Exception as error:
            QMessageBox.warning(self, "Missing input", str(error))
            return
        self.output_path = settings.output_path
        self.output_edit.setText(self.output_path)
        self.progress_bar.setValue(0)
        self.start_button.setEnabled(False)
        self.log_box.clear()
        self.thread = QThread(self)
        self.worker = AudioProcessWorker(settings)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.status.connect(self.log)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self.processing_finished)
        self.worker.failed.connect(self.processing_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self.cleanup_thread)
        self.thread.start()

    def cleanup_thread(self):
        self.thread = None
        self.worker = None
        self.start_button.setEnabled(True)

    def processing_finished(self, output_path):
        self.output_path = output_path
        self.output_edit.setText(output_path)
        self.progress_bar.setValue(100)
        self.log(f"Done: {output_path}")
        QMessageBox.information(self, "Finished", f"Saved:\n{output_path}")

    def processing_failed(self, error_text):
        self.progress_bar.setValue(0)
        self.log("Processing failed.")
        self.log(error_text)
        QMessageBox.critical(self, "Processing failed", error_text)

    def play_path(self, file_path):
        if not file_path or not Path(file_path).exists():
            QMessageBox.warning(self, "No file", "The selected audio file does not exist yet.")
            return
        self.player.setSource(QUrl.fromLocalFile(file_path))
        self.player.play()
        self.log(f"Playing: {file_path}")

    def open_output_folder(self):
        target_path = Path(self.output_path).parent if self.output_path else Path.home()
        try:
            os.startfile(str(target_path))
        except Exception as error:
            QMessageBox.warning(self, "Open folder failed", str(error))

    def closeEvent(self, event):
        if self.thread is not None and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(1500)
        event.accept()


# ------------------------- Program entry point -------------------------

def main():
    app = QApplication(sys.argv)
    window = AudioEnhancerWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
