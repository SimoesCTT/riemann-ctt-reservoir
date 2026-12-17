"""Free Spoken Digit Dataset (FSDD) loading + framing.

Real recorded speech: 3,000 wav files, 6 speakers, 10 digits, 8 kHz.
Dataset is NOT vendored in this repo; point FSDD_DIR at a local checkout
of https://github.com/Jakobovski/free-spoken-digit-dataset (recordings/).
Framing: 25 ms window / 10 ms hop, Hann, 24 log-mel bands (100-4000 Hz),
per-utterance mean/std normalisation per band.
"""
import os
import wave
from pathlib import Path

import numpy as np

FSDD_DIR = Path(os.environ.get(
    "FSDD_DIR", "/tmp/fsdd/free-spoken-digit-dataset-master/recordings"))


def load_wav(path):
    with wave.open(str(path)) as w:
        n, sr = w.getnframes(), w.getframerate()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(float)
    x /= 32768.0
    peak = np.max(np.abs(x)) or 1.0
    return x / peak, sr


def phase_scramble(x, rng):
    """Destroy phase, keep magnitude spectrum exactly (same length)."""
    X = np.fft.rfft(x)
    phases = rng.uniform(0, 2 * np.pi, len(X))
    phases[0] = 0
    if len(x) % 2 == 0:
        phases[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * phases), n=len(x))


def _mel_filterbank(sr=8000, n_fft=256, n_bands=24, f_lo=100, f_hi=4000):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)
    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(f_lo), hz2mel(f_hi), n_bands + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_bands, n_fft // 2 + 1))
    for b in range(n_bands):
        for k in range(bins[b], bins[b + 1]):
            fb[b, k] = (k - bins[b]) / max(1, bins[b + 1] - bins[b])
        for k in range(bins[b + 1], bins[b + 2]):
            fb[b, k] = (bins[b + 2] - k) / max(1, bins[b + 2] - bins[b + 1])
    return fb


_FB = _mel_filterbank()


def frame_features(x, sr=8000):
    """Waveform -> (T, 24) log-mel sequence, per-band normalised."""
    win, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n_frames = 1 + (len(x) - win) // hop
    frames = np.stack([x[i * hop:i * hop + win] for i in range(n_frames)])
    frames = frames * np.hanning(win)
    spec = np.abs(np.fft.rfft(frames, n=256, axis=1)) ** 2
    mel = np.log(spec @ _FB.T + 1e-8)
    mel = (mel - mel.mean(0)) / (mel.std(0) + 1e-8)
    return mel


def load_fsdd(scramble=False, seed=0, noise_snr_db=None):
    """Return list of dicts {label, speaker, feats (T,24)}."""
    rng = np.random.default_rng(seed + 31337)
    items = []
    for path in sorted(FSDD_DIR.glob("*.wav")):
        label, speaker, _idx = path.stem.split("_")
        x, sr = load_wav(path)
        if scramble:
            x = phase_scramble(x, rng)
        if noise_snr_db is not None:
            sig_p = np.mean(x ** 2)
            noise_p = sig_p / (10 ** (noise_snr_db / 10))
            x = x + rng.standard_normal(len(x)) * np.sqrt(noise_p)
        items.append({"label": int(label), "speaker": speaker,
                      "feats": frame_features(x, sr)})
    return items


def speakers(items):
    return sorted({it["speaker"] for it in items})


# --- V3 phase-native / waveform-level inputs (same framing as mel) ---

def _stft(x, sr=8000):
    win, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n_frames = 1 + (len(x) - win) // hop
    frames = np.stack([x[i * hop:i * hop + win] for i in range(n_frames)])
    frames = frames * np.hanning(win)
    return np.fft.rfft(frames, n=256, axis=1)  # (T, 129) complex


def _complex_mel(x, sr=8000):
    """(T, 24) complex: mel-filterbank weighted average of complex STFT.

    Unlike log-mel magnitudes this keeps each band's phase. Weighted
    averaging (not power pooling) is what preserves a meaningful band
    phase; weights are normalised per band.
    """
    spec = _stft(x, sr)
    w = _FB / np.maximum(_FB.sum(1, keepdims=True), 1e-12)
    return spec @ w.T


def complex_mel_features(x, sr=8000, with_mag=False, norm="band"):
    """Phase-native framing: [Re, Im] per mel band (48 dim).
    norm='band': each band divided by its per-utterance RMS (level
    normalised per band; destroys the cross-band spectral envelope).
    norm='global': one per-utterance RMS for all bands (envelope and
    phase both kept). with_mag appends v2 log-mel (72 dim)."""
    c = _complex_mel(x, sr)
    if norm == "global":
        rms = np.sqrt(np.mean(np.abs(c) ** 2)) + 1e-8
    else:
        rms = np.sqrt(np.mean(np.abs(c) ** 2, axis=0)) + 1e-8
    cn = c / rms
    feats = np.concatenate([cn.real, cn.imag], axis=1)
    if with_mag:
        feats = np.concatenate([feats, frame_features(x, sr)], axis=1)
    return feats


def baseband_complex_mel_features(x, sr=8000, with_mag=False,
                                  norm="band"):
    """Complex mel demodulated to baseband: each band's complex value
    derotated by the phase advance expected at its centre frequency,
    c_b(t) * exp(-i * 2*pi*f_c * t_hop). Absolute STFT phase at a 10 ms
    hop rotates by many cycles/frame in high bands (near-random); after
    derotation Re/Im are slowly varying and carry band phase/frequency
    offset information the reservoir can actually integrate. 48 dim,
    or 72 with log-mel appended."""
    c = _complex_mel(x, sr)
    hop = int(0.010 * sr)
    t = np.arange(len(c))[:, None]
    derot = np.exp(-2j * np.pi * _band_centres(sr)[None, :] * hop * t / sr)
    cb = c * derot
    if norm == "global":
        rms = np.sqrt(np.mean(np.abs(cb) ** 2)) + 1e-8
    else:
        rms = np.sqrt(np.mean(np.abs(cb) ** 2, axis=0)) + 1e-8
    cn = cb / rms
    feats = np.concatenate([cn.real, cn.imag], axis=1)
    if with_mag:
        feats = np.concatenate([feats, frame_features(x, sr)], axis=1)
    return feats


def _band_centres(sr=8000, n_bands=24, f_lo=100, f_hi=4000):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)
    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(f_lo), hz2mel(f_hi), n_bands + 2))
    return pts[1:-1]


def mag_dphase_features(x, sr=8000):
    """Log-mel (24) + [cos, sin] of per-band phase-advance deviation (48)
    = 72 dim. Deviation = observed frame-to-frame phase advance minus
    the advance expected at the band centre (instantaneous-frequency
    offset); alignment-invariant, unlike absolute phase."""
    c = _complex_mel(x, sr)
    hop = int(0.010 * sr)
    expected = 2 * np.pi * _band_centres(sr) * hop / sr
    dphi = np.zeros_like(c, dtype=float)
    if len(c) > 1:
        dphi[1:] = np.angle(c[1:] * np.conj(c[:-1])) - expected
        dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    return np.concatenate([frame_features(x, sr),
                           np.cos(dphi), np.sin(dphi)], axis=1)


def analytic_waveform_features(x, decim=32):
    """Waveform-level input: analytic signal (Hilbert via FFT),
    block-averaged over `decim` samples (lowpass + decimate), channels
    [Re, Im, |.|]. Step rate 8000/decim Hz. No framing, no mel: the
    reservoir sees a decimated complex waveform + envelope."""
    n = len(x)
    X = np.fft.rfft(x)
    h = np.zeros(len(X))
    h[0] = 1.0
    if n % 2 == 0:
        h[-1] = 1.0
        h[1:-1] = 2.0
    else:
        h[1:] = 2.0
    # irfft(X*h) = 2x and irfft(-i*X*h) = 2*H(x) (Hilbert transform),
    # up to DC/Nyquist terms; hence the 0.5.
    xa = 0.5 * (np.fft.irfft(X * h, n=n)
                + 1j * np.fft.irfft(-1j * X * h, n=n))
    m = (n // decim) * decim
    blocks = xa[:m].reshape(-1, decim).mean(1)
    return np.stack([blocks.real, blocks.imag, np.abs(blocks)], axis=1)
