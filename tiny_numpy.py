"""Small hybrid emulator for research. Takes wavedet features and a raw 10 s ECG.
No training framework. Keep these measurements and this model separate from clinical reports.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.special import expit

band = butter(3, [0.5, 40], fs=500, output="sos", btype="bandpass")


def beat(x):
    u = sosfiltfilt(band, x, axis=0)
    norm = np.sqrt(np.mean((u[4:] - u[:-4]) ** 2, axis=1))
    env = uniform_filter1d(np.pad(norm, (2, 2)), size=14)
    height = max(np.percentile(env, 94) * 0.6, 1.0e-6)
    peaks = find_peaks(env, distance=132, height=height)[0]
    peaks = peaks[(peaks >= 120) & (peaks <= 4880)]
    if not len(peaks):
        peaks = np.array([120 + np.argmax(env[120:4881])])
    centers = [j - 12 + np.argmax(norm[j - 12 : j + 13]) + 2 for j in peaks]
    bank = np.stack([u[j - 96 : j + 96] for j in centers])
    bank -= np.median(bank[:, :20, :], axis=1, keepdims=True)
    signal = np.median(bank, axis=0)
    # Compress high voltage while preserving polarity and relative amplitudes.
    return np.arcsinh(signal * 5).astype("float32"), len(centers)


class Tiny:
    def __init__(self, path=None, compressed=False):
        path = Path(path) if path else Path(__file__).resolve().parent / "weights"
        self.settings = json.loads((path / "preprocess.json").read_text())
        with np.load(
            path / ("tiny8.npz" if compressed else "tiny.npz"), allow_pickle=False
        ) as archive:
            self.params = [
                archive[k] * archive[k + "scale"]
                if k + "scale" in archive
                else archive[k]
                for k in archive.files
                if not k.endswith("scale")
            ]
        assert len(self.params) == 23

    def standardize(self, x, p):
        x = np.asarray(x, float).reshape(-1, 40)
        feats = np.column_stack([x, np.isnan(x), np.asarray(p, float).reshape(-1)])
        if np.isinf(feats).any():
            raise ValueError("non-finite features")
        m = self.settings
        return np.clip(
            (np.where(np.isnan(feats), m["impute"], feats) - m["mean"]) / m["scale"],
            -7.0,
            7.0,
        ).astype("float32")

    def forward(self, features, templates):
        # Keras Conv1D with stride 2 and SAME padding, in channels-last format.
        a = self.params
        h = np.asarray(templates, np.float32)
        if h.shape != (len(features), 192, 12) or not np.isfinite(h).all():
            raise ValueError("invalid template")

        def act(x):
            return x * expit(x)

        for i in (0, 5, 10):
            w, g, b, mean, var = a[i : i + 5]
            pad = len(w) - 2
            hp = np.pad(h, ((0, 0), (pad // 2, pad - pad // 2), (0, 0)))
            win = np.lib.stride_tricks.sliding_window_view(hp, len(w), axis=1)[
                :, ::2
            ].transpose(0, 1, 3, 2)
            conv = win.reshape(-1, len(w) * h.shape[2]) @ w.reshape(-1, w.shape[2])
            h = act((conv - mean) * (g / np.sqrt(var + 0.001)) + b).reshape(
                len(h), -1, w.shape[2]
            )
        wave = h.reshape(len(h), 8, 3, 10).mean(axis=2).reshape(len(h), 80)
        t = act(features @ a[15] + a[16])
        r = act(wave @ a[17] + a[18])
        fusion = act(np.column_stack([r, t]) @ a[19] + a[20])
        return (fusion @ a[21] + a[22]).ravel()

    def margin(self, record, signal_mv):
        # Required order I II III aVR aVL aVF V1 V2 V3 V4 V5 V6
        x = np.asarray(signal_mv, float)
        if (
            x.shape != (5000, 12)
            or not np.isfinite(x).all()
            or np.ptp(x, axis=0).max() == 0
        ):
            raise ValueError("expected 5000 x 12 finite samples, 500 Hz in mV")
        s = self.settings
        v = self.standardize([record[k] for k in s["features"]], record[s["flag"]])
        template, _ = beat(x)
        return float(self.forward(v, template[None, :, :])[0])
