"""Öznitelik Çıkarma Modülü (FG-3). Çıktılar diske kaydedilir, tekrar tekrar hesaplanmaz."""
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

from . import config as C
from .preprocess import preprocess

MFCC_DIM = C.N_MFCC * 4          # mean, std, delta-mean, delta-std
LOGMEL_SHAPE = (C.N_MELS, 1 + C.CLIP_SAMPLES // C.HOP)


def mfcc_vector(y: np.ndarray) -> np.ndarray:
    """SVM için sabit uzunlukta vektör: 40 MFCC + 40 delta -> ortalama ve std = 160 boyut."""
    m = librosa.feature.mfcc(y=y, sr=C.SR, n_mfcc=C.N_MFCC, n_fft=C.N_FFT,
                             hop_length=C.HOP, n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
    d = librosa.feature.delta(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)


def logmel(y: np.ndarray) -> np.ndarray:
    """CNN için 2B 'görüntü': (64 mel bandı x 101 zaman çerçevesi), dB ölçeğinde."""
    S = librosa.feature.melspectrogram(y=y, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP,
                                       n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0)
    return librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def extract_both(y: np.ndarray):
    return mfcc_vector(y), logmel(y)


def cache_tag(tag: str, pad: "str | None" = None) -> str:
    """Önbellek adı dolgu modunu içerir: ('clean', zero) -> clean, ('clean', repeat) -> clean_repeat,
    ('snr10', repeat) -> snr10_repeat. Böylece farklı dolguyla üretilmiş önbellek yanlışlıkla okunamaz.
    (zero için sonek yok: ilk üretilen önbelleklerle geriye uyumlu.)"""
    pad = pad or C.PAD_MODE
    if pad == "zero" or tag.endswith(f"_{pad}"):
        return tag
    return f"{tag}_{pad}"


def build_cache(meta: pd.DataFrame, tag: str = "clean", transform=None, pad: "str | None" = None):
    """meta'daki her dosya için öznitelikleri çıkarıp data/features/<tag>[_<dolgu>]_*.npy olarak kaydeder.
    transform: (y, row) -> y  (örn. gürültü ekleme). Satır sırası meta ile aynıdır.
    pad: kısa klip dolgu yöntemi (None -> config.PAD_MODE). Dosya adına cache_tag ile eklenir."""
    pad = pad or C.PAD_MODE
    tag = cache_tag(tag, pad)
    out_m = C.FEAT_DIR / f"{tag}_mfcc.npy"
    out_l = C.FEAT_DIR / f"{tag}_logmel.npy"
    if out_m.exists() and out_l.exists():
        return np.load(out_m), np.load(out_l)
    C.FEAT_DIR.mkdir(parents=True, exist_ok=True)
    M = np.zeros((len(meta), MFCC_DIM), np.float32)
    L = np.zeros((len(meta), *LOGMEL_SHAPE), np.float32)
    for i, row in enumerate(tqdm(meta.itertuples(), total=len(meta), desc=f"oznitelik[{tag}]")):
        y = preprocess(row.path, pad=pad)
        if transform is not None:
            y = transform(y, row)
        M[i], L[i] = extract_both(y)
    np.save(out_m, M)
    np.save(out_l, L)
    return M, L
