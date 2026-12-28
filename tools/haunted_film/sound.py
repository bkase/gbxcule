"""Mix the dry voice, original score and foley to a stereo print master."""

from pathlib import Path

import numpy as np
from scipy import signal  # pyright: ignore[reportMissingImports]
from scipy.io import wavfile  # pyright: ignore[reportMissingImports]
from scipy.ndimage import (  # pyright: ignore[reportMissingImports]
    gaussian_filter1d,
    maximum_filter1d,
)

root = Path("target/film/sound")
rate = 48000


def read(name):
    sr, x = wavfile.read(root / (name + ".wav"))
    assert sr == rate and x.shape[1] == 2
    return x.astype(np.float32) / 32768


def rms(x):
    return np.sqrt(np.mean(x * x) + 1e-11)


def fade(x, n):
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n).reshape((-1,) + (1,) * (x.ndim - 1))
    x[-n:] *= np.linspace(1, 0, n).reshape((-1,) + (1,) * (x.ndim - 1))
    return x


def voice(i):
    x = read(f"vo{i}" if isinstance(i, int) else i).mean(axis=1)
    if i == 2:
        # Tighten the repeated syllable in "learning Cut". Preserve the next cue.
        a, b, c = [round(t * rate) for t in (15.124, 15.284, 15.96)]
        x[a - 840 : a] *= np.linspace(1, 0, 840)
        x[b : b + 240] *= np.linspace(0, 1, 240)
        x[a:c] = np.pad(x[b:c], (0, b - a))
    x = signal.sosfilt(signal.butter(2, 75, "highpass", fs=rate, output="sos"), x)
    return fade(np.asarray(x) * 0.118 / rms(x), 380)


def envelope(x):
    # 10 ms windows with short lookahead
    v = (x.reshape(-1, 480, *x.shape[1:]) ** 2).mean(
        axis=tuple(range(1, x.ndim + 1))
    ) ** 0.5
    return np.repeat(gaussian_filter1d(maximum_filter1d(v, 22), 9), 480)


# Keep the original "Eight badges" and crossfade in the pause before the pickup.
blend = np.clip((np.arange(rate * 20) / rate - 1.71) / 0.04, 0, 1)
last = voice(5) * (1 - blend) + voice("invitation") * blend
vox = np.concatenate([voice(i) for i in range(5)] + [last])
bed = read("score")
# Lift music in breaks, preserving the opening clicks and the final digital chime.
gain = 0.104 - 0.056 * np.minimum(1, envelope(vox) / 0.12)
bed *= (gain / (0.65 * rms(bed) + 0.35 * np.maximum(0.03, envelope(bed))))[:, None]
mix = bed + vox[:, None]
reel = read("foley")
clips = [
    (0, 0.52),
    (2, 2.56),
    (4.08, 5.1),
    (6, 6.72),
    (6.81, 9.47),
    (9.9, 10.74),
    (11.96, 13.5),
    (13.95, 14.54),
    (14.54, 16.48),
]


def effect(when, idx, vol, pan=0, speed=1):
    a, b = clips[idx]
    x = reel[round(a * rate) : round(b * rate)]
    if speed != 1:
        x = signal.resample(x, round(len(x) / speed))
    x = fade(x, 400) * vol / np.max(np.abs(x))
    start = round(when * rate)
    mix[start : start + len(x)] += x * np.sqrt([1 - pan, 1 + pan])


for k in [
    (3.45, 3, 0.13),
    (5.95, 2, 0.22),
    (9.55, 2, 0.20),
    (12, 4, 0.095),
    (17.47, 2, 0.19),
    (22.52, 3, 0.12),
    (27.72, 2, 0.22),
    (32.62, 3, 0.15),
    (35.55, 2, 0.21),
    (39.57, 3, 0.17),
    (40.14, 4, 0.095),
    (43.57, 2, 0.22),
    (44.07, 0, 0.11, -0.65),
    (45.87, 0, 0.11, 0, 1.1),
    (47.94, 0, 0.11, 0.65, 1.2),
    (50.47, 3, 0.13),
    (53.36, 3, 0.10),
    (55.71, 5, 0.048),
    (59.48, 2, 0.18),
    (60.22, 4, 0.12),
    (63.25, 6, 0.07),
    (68.35, 8, 0.10),
    (70.6, 2, 0.2),
    (73.12, 4, 0.10),
    (75.42, 3, 0.14),
    (78.08, 5, 0.08),
    (79.55, 2, 0.15),
    (81.12, 1, 0.13, -0.5, 0.78),
    (82.27, 1, 0.12, 0, 1),
    (83.45, 1, 0.12, 0.5, 1.2),
    (84.2, 3, 0.15),
    (86.94, 1, 0.21),
    (87.43, 2, 0.17),
    (91.9, 4, 0.063),
    (94.13, 0, 0.23),
    (97.0, 0, 0.16),
    (99.52, 2, 0.17),
    (100.08, 8, 0.09),
    (101.6, 3, 0.14),
    (102.54, 1, 0.14, 0.17, 1.07),
    (102.98, 1, 0.15, 0.53, 0.85),
    (104.79, 2, 0.19),
    (106.71, 0, 0.22, -0.14),
    (108.78, 8, 0.19),
    (112.32, 3, 0.15),
    (113.80, 0, 0.17, -0.13),
    (115.28, 2, 0.18),
    (116.03, 1, 0.10, 0.23, 1.17),
]:
    effect(*k)

master = fade(0.925 * np.tanh(mix * 1.28), 740)
assert len(master) == 120 * rate
wavfile.write(root / "master.wav", rate, (master * 32767).astype(np.int16))
