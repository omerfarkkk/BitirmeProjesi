"""Gerçek veri gelmeden tüm hattı denemek için SAHTE veri üretir (duman testi).
Sonuçlar anlamsızdır; sadece kodun uçtan uca çalıştığını gösterir.
Gerçek veriye geçmeden önce data/raw/custom ve data/raw/noise'u silin.

  python scripts/make_synthetic.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

rng = np.random.default_rng(0)
SR = 22050


def event(kind, dur):
    n = int(SR * dur)
    t = np.arange(n) / SR
    y = 0.02 * rng.standard_normal(n)
    pos = rng.integers(0, max(1, n - SR))
    if kind == "silah":      # kısa geniş bantlı patlama, üstel sönüm
        L = int(0.25 * SR); env = np.exp(-np.arange(L) / (0.03 * SR))
        y[pos:pos + L] += rng.standard_normal(L) * env
    elif kind == "cam":      # yüksek frekanslı çınlamalar
        L = int(0.6 * SR); tt = np.arange(L) / SR
        for f in rng.uniform(3000, 7000, 5):
            y[pos:pos + L] += 0.3 * np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.15)
    elif kind == "ciglik":   # perdesi değişen tiz ton
        L = int(0.9 * SR); tt = np.arange(L) / SR
        f = 900 + 300 * np.sin(2 * np.pi * 3 * tt)
        y[pos:pos + L] += 0.5 * np.sin(2 * np.pi * np.cumsum(f) / SR)
    else:                    # normal: alçak frekanslı uğultu + konuşmamsı modülasyon
        y += 0.2 * np.sin(2 * np.pi * rng.uniform(80, 300) * t) * (1 + np.sin(2 * np.pi * 4 * t))
    return (y / np.abs(y).max() * 0.9).astype(np.float32)


for cls, n_groups in [("silah", 30), ("cam", 35), ("ciglik", 35), ("normal", 60)]:
    d = C.CUSTOM_DIR / cls
    d.mkdir(parents=True, exist_ok=True)
    for g in range(n_groups):
        for part in range(2):  # aynı kayıttan 2 parça -> aynı grup olmalı
            sf.write(d / f"{cls}{g:03d}__p{part}.wav", event(cls, rng.uniform(1, 4)), SR)

C.NOISE_DIR.mkdir(parents=True, exist_ok=True)
for i in range(5):
    sf.write(C.NOISE_DIR / f"noise{i}.wav", (0.3 * rng.standard_normal(SR * 5)).astype(np.float32), SR)
print("Sentetik veri:", C.CUSTOM_DIR, C.NOISE_DIR)
