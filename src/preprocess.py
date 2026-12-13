"""Ön İşleme Modülü (FG-1, FG-2). Eğitim, değerlendirme ve prototip AYNI fonksiyonu kullanır."""
import numpy as np
import librosa
import soundfile as sf

from . import config as C


def load_audio(path_or_file, sr: int = C.SR) -> np.ndarray:
    """Herhangi bir örnekleme hızındaki mono/stereo WAV'ı 16 kHz mono float32'ye çevirir."""
    y, file_sr = sf.read(path_or_file, dtype="float32", always_2d=True)
    y = y.mean(axis=1)                                   # stereo -> mono
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y.astype(np.float32)


def peak_normalize(y: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    peak = np.max(np.abs(y)) if y.size else 0.0
    return y / (peak + eps) if peak > eps else y


def pad_to(y: np.ndarray, n: int, mode: str) -> np.ndarray:
    """Kısa sinyali n örneğe tamamlar. zero: sona sessizlik; repeat: sinyal kendini tekrar eder."""
    if mode not in C.PAD_MODES:
        raise ValueError(f"bilinmeyen dolgu yontemi: {mode} (secenekler: {C.PAD_MODES})")
    if mode == "repeat" and len(y) > 0:
        return np.tile(y, -(-n // len(y)))[:n]
    return np.pad(y, (0, n - len(y)))


def fix_length(y: np.ndarray, n: int = C.CLIP_SAMPLES, hop: int = C.HOP, pad: "str | None" = None) -> np.ndarray:
    """2 sn sabit uzunluk.
    - Uzun kayıt: enerjisi EN YÜKSEK 2 sn'lik pencere alınır. (Silah sesi gibi kısa olaylar
      kaydın ortasında/sonunda olabilir; ilk 2 sn'yi kesmek olayı kaçırır.)
      Bu kural etikete bakmaz, bu yüzden prototipte de aynen uygulanabilir.
    - Kısa kayıt: config.PAD_MODE'a göre tamamlanır (zero: sona sessizlik, repeat: tekrar).
    """
    if len(y) == n:
        return y
    if len(y) < n:
        return pad_to(y, n, pad or C.PAD_MODE)
    # Pencere enerjileri kümülatif toplamla O(N): 30 sn'lik klipte ~3 ms
    # (np.convolve ile aynı pencereyi seçer ama ~1000 kat yavaştı: ~3 sn).
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    starts = np.arange(0, len(y) - n + 1, hop)
    start = int(starts[np.argmax(c[starts + n] - c[starts])])
    return y[start:start + n]


def preprocess(path_or_file, pad: "str | None" = None) -> np.ndarray:
    """Dosya -> 16 kHz, mono, normalize, 2 sn. pad=None ise config.PAD_MODE kullanılır."""
    return fix_length(peak_normalize(load_audio(path_or_file)), pad=pad)
