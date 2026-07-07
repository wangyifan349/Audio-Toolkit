# Orange Audio Toolkit 🎧🔥

Orange Audio Toolkit is a small PyQt6 desktop toolkit for local audio analysis, visualization, denoising, and basic enhancement. It contains two independent GUI applications: one for inspecting audio signals and extracting audio features, and one for applying practical DSP-based cleanup and clarity processing. The project is designed to be understandable, hackable, and useful for experiments with common audio-processing workflows.

## Included applications ✨

`audio_analysis_tool_final.py` is the analysis and visualization application. It opens an audio file, plays it, analyzes the signal with `librosa`, and displays local real-time views around the current playback position. It can also export analysis results as human-readable text, structured JSON, NumPy arrays, and PNG figures. This tool is useful for inspecting frequency distribution, timbre-related features, loudness changes, pitch estimates, and local signal behavior.

`orange_audio_enhancer_gui_v2.py` is the denoising and enhancement application. It opens an audio file through the Windows file picker, automatically creates a timestamped output filename beside the original file, processes the audio in a worker thread, and writes a modified WAV file. It provides common DSP operations such as spectral-gate denoising, high-pass and low-pass filtering, 50/60 Hz notch filtering, EQ-based de-mudding, presence and air enhancement, simplified de-essing, pitch shifting, time stretching, compression, and peak normalization.

## Design goals 🧭

The analyzer emphasizes local real-time inspection. A full song displayed as a single dense image can be difficult to read and expensive to render, so the tool focuses on the current playback area. As playback moves, the visualizations update around the current time. This makes the waveform, FFT spectrum, Mel spectrogram, MFCC, Chroma, spectral contrast, feature curves, and pitch estimate easier to interpret.

The enhancer emphasizes practical cleanup. It is not a professional mastering suite and not an AI restoration model. It uses conventional digital signal processing to reduce common problems such as background noise, low-frequency rumble, electrical hum, muddiness, harshness, unstable loudness, and overly quiet peaks. It saves a new file rather than overwriting the original.

The code is structured around clear functions and worker threads. Heavy operations such as loading, feature extraction, denoising, filtering, and saving run outside the GUI thread. This improves responsiveness and makes the algorithms easier to inspect or modify.

## Audio analysis concepts 📊

Waveform is the amplitude of the signal over time. It is useful for checking silence, clipping, transients, fades, peaks, and overall structure. It is a time-domain view and does not directly explain which frequencies are present.

FFT spectrum shows how much energy exists at different frequencies in a local window. Low frequencies often correspond to bass, rumble, kick drums, or low voice components. Mid frequencies contain much of the body of speech, vocals, guitars, piano, and many instruments. High frequencies include brightness, cymbals, hiss, air, and sibilance. A local FFT is useful because the spectrum of music and speech changes constantly over time.

Mel spectrogram is a time-frequency representation mapped onto the Mel scale, which is closer to human pitch perception than a linear frequency axis. It is widely used in speech processing, music information retrieval, and machine-learning audio pipelines. In practical reading, brighter areas usually indicate stronger energy in a time-frequency region.

MFCC means Mel-Frequency Cepstral Coefficients. MFCCs are derived from the Mel-frequency spectrum and describe the broad spectral envelope of a sound. They are strongly related to timbre rather than lyrics, emotion, or exact pitch. MFCCs are commonly used in speech recognition, speaker characterization, audio classification, and music information retrieval. In this project, the visual MFCC display is row-normalized so its pattern remains readable; raw values may still be saved separately when full analysis output is generated.

Chroma maps audio energy into the 12 pitch classes: C, C#, D, D#, E, F, F#, G, G#, A, A#, and B. It folds across octaves, so C3 and C4 both contribute to the C pitch class. Chroma is useful for rough harmonic analysis, chord tendencies, key-related experiments, and musical structure inspection. It is less informative for non-tonal noise or purely percussive material.

Spectral contrast measures the difference between spectral peaks and valleys in frequency bands. It can describe aspects of texture and separation. Higher contrast often means some components stand out clearly from the surrounding spectrum, while lower contrast can indicate flatter or more noise-like content.

RMS is a short-time energy measure and is often used as a loudness-related descriptor. Zero crossing rate counts how often the waveform crosses zero and can increase with noisy, high-frequency, or percussive content. Spectral centroid is often interpreted as a brightness descriptor because it estimates the center of spectral mass. Spectral bandwidth describes how widely the spectrum is spread. Spectral rolloff estimates a frequency below which a selected percentage of spectral energy lies. Spectral flatness compares a spectrum to a noise-like distribution. Onset strength highlights attacks and transient activity.

Pitch estimation attempts to estimate the fundamental frequency. It is most reliable for monophonic voice or single-instrument material. It can become unstable with chords, drums, dense mixes, reverb, strong noise, or overlapping instruments. The pitch curve should be treated as an approximate analysis aid rather than a perfect transcription.

## Audio enhancement concepts 🛠️

Spectral-gate denoising estimates noise-like energy in the frequency domain and suppresses components that appear to be noise. It can help with fan noise, room tone, mild hiss, and stable background noise. It should be used carefully because strong reduction can create watery, metallic, or robotic artifacts. Moderate reduction is often more natural than maximum reduction.

High-pass filtering attenuates frequencies below a cutoff point. It is commonly used to reduce low-frequency rumble, wind noise, mic handling noise, desk vibration, and unnecessary sub-bass. For speech, a cutoff around 60-100 Hz is often reasonable. For music, the cutoff should be more conservative if bass content matters.

Low-pass filtering attenuates frequencies above a cutoff point. It can reduce hiss and harsh high-frequency noise, but it also removes brightness and detail. If the cutoff is too low, music becomes dull and speech loses clarity.

Notch filtering attenuates a very narrow frequency band. It is useful for electrical hum at 50 Hz or 60 Hz and sometimes their harmonics. Because a notch filter is narrow, it can be less destructive than broad EQ when the problem frequency is known.

De-mud EQ reduces excessive low-mid energy, commonly around 200-500 Hz. Too much energy in this region can make recordings sound boxy, cloudy, or muffled. A small cut can improve clarity, but too much can make audio thin or unnatural.

Presence boost increases energy in the upper-mid region, often around 2-6 kHz. This region is important for speech intelligibility, vocal presence, guitar articulation, and many instrument details. Excessive boost can make audio harsh or fatiguing.

Air enhancement usually means a gentle high-shelf boost above roughly 8 kHz. It can add openness and brightness, but it can also make hiss and compression artifacts more obvious. It is best used lightly.

De-essing reduces harsh sibilance, usually around the upper-mid and high-frequency region. In professional audio, a de-esser is normally dynamic and reacts only when sibilance appears. This project uses a simplified EQ-style approach, so it is useful but not equivalent to a full dynamic de-esser.

Clarity repair in this project is a conventional DSP chain: reduce muddiness, add moderate presence, and add a small amount of air. It can improve perceived clarity when audio feels muffled, but it cannot reconstruct high-frequency information that was never captured or was destroyed by compression.

Pitch shifting changes the pitch of the whole signal by semitones. It is useful for basic key changes or sound design. It is not the same as note-by-note pitch correction, vocal tuning, or Auto-Tune-style scale correction.

Time stretching changes duration while attempting to preserve pitch. Small changes can be useful. Extreme changes can create phasing, smearing, transient loss, or robotic artifacts.

Compression reduces dynamic range by making loud parts less dominant relative to quieter parts. It can improve speech consistency and perceived loudness, but too much compression can reduce musical dynamics and make audio sound flat.

Peak normalization scales the whole signal so the highest peak reaches a target level. It does not equalize loudness over time and does not replace loudness normalization standards. It is simply a final gain adjustment to avoid very quiet output or clipping.

## Practical workflow 🎚️

For noisy speech, start with moderate denoising, high-pass filtering, optional 50/60 Hz notch filtering, mild de-mud, a small presence boost, de-essing if needed, compression, and peak normalization. For music, use lighter denoising, conservative high-pass filtering, gentle de-mud, small presence and air adjustments, and normalization. Strong denoising should be used only when noise is more distracting than artifacts.

For muffled audio, first reduce low-mid muddiness and then add a small amount of presence. Add air carefully because it may also reveal hiss. If the recording has very little high-frequency information, EQ cannot fully restore it. The best result is usually a perceptual improvement, not true reconstruction.

For electrical hum, use notch filtering at 50 Hz or 60 Hz depending on the recording. If hum has strong harmonics, additional notch filters may be needed, but this tool keeps the interface simple.

## Output behavior 📁

The analyzer can export reports, JSON data, NumPy arrays, and visual figures. The enhancer writes a new timestamped WAV file beside the source audio file and does not overwrite the original. This makes testing multiple settings safer.

## Threading and performance 🧵

Audio loading, feature extraction, denoising, filtering, and saving may be expensive for long files. Both tools use worker threads for heavy tasks so the PyQt6 GUI thread is not blocked. This improves responsiveness, but very long files or aggressive processing chains can still take time depending on CPU speed and audio length.

## Installation 📦

Install dependencies with `pip install -r requirements.txt`. Run the analyzer with `python audio_analysis_tool_final.py`. Run the enhancer with `python orange_audio_enhancer_gui_v2.py`.

## Limitations ⚠️

These tools are practical desktop utilities, not professional mastering software. Results depend heavily on the original recording quality. Denoising can introduce artifacts, EQ can make audio harsh if overused, pitch shifting and time stretching can create digital artifacts, and no traditional DSP chain can perfectly recover information that was never recorded.

## 📜 License

This project is licensed under **GNU GPLv3-only**. Both `audio_analysis_tool_final.py` and `orange_audio_enhancer_gui_v2.py` are released under the **GPL-3.0-only** license. You may use, study, modify, and redistribute the code under GPLv3 terms, but redistributed modified versions must remain under the same license.

**SPDX License Identifier:** `GPL-3.0-only`

## Dependencies and open-source credits 🙏

This project uses excellent open-source Python tools and audio libraries. Thanks to the open-source community for making local audio analysis and DSP experimentation accessible.

- [librosa](https://github.com/librosa/librosa) for audio analysis, Mel spectrograms, MFCC, Chroma, spectral features, pitch utilities, pitch shifting, and time stretching.
- [noisereduce](https://github.com/timsainb/noisereduce) for spectral-gate noise reduction.
- [SoundFile](https://github.com/bastibe/python-soundfile) for audio file reading and writing.
- [SciPy](https://github.com/scipy/scipy) for signal processing filters and numerical routines.
- [NumPy](https://github.com/numpy/numpy) for array operations and numerical computation.
- [Matplotlib](https://github.com/matplotlib/matplotlib) for visualization and saved figures.
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) for the desktop GUI framework.
