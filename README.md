# Audio Denoising Using 1D Convolutional Autoencoders

A **PyTorch** implementation of a time-domain **1D Convolutional Denoising Autoencoder** designed to reconstruct clean audio waveforms directly from noisy signals without intermediate spectrogram conversion.

## Architecture & Approach

- **Encoder:** Strided 1D convolution (`nn.Conv1d`, 1 → 32 channels, `kernel_size=2048`, `stride=512`) with `tanh` activation to learn waveform filterbank representations.
- **Decoder:** Transposed 1D convolution (`nn.ConvTranspose1d`, 32 → 1 channel, `kernel_size=2048`, `stride=512`) reconstructing the denoised time-domain signal.
- **Training:** Waveform loading and normalization via `librosa` / `scipy.io.wavfile`, trained with `MSELoss`, `Adam`, and circular time-shift augmentation across epochs.

## Repository Contents

- `Denoising_using_autoencoder.ipynb` — Core `Convautoenc` PyTorch model, signal-to-tensor utilities, and training loop.
- `Denoise.ipynb` — Experiments evaluating waveform denoising across speech and music audio samples.

## Tech Stack

`Python` · `PyTorch` · `librosa` · `SciPy` · `NumPy` · `Matplotlib`
