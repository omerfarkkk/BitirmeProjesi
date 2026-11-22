"""Gürültü Ekleme Modülü (FG-5). SADECE test katlarına uygulanır; eğitimde ve prototipte kullanılmaz."""
import numpy as np

from . import config as C


def active_power(y: np.ndarray, frame: int = C.HOP, rel_db: float = -30.0) -> float:
    """Sinyal gücü, sadece 'aktif' çerçeveler üzerinden (sessizlikle doldurulmuş kısım hariç).
    Kısa bir silah sesi 2 sn'ye tamamlandığında tüm klip üzerinden güç hesaplamak
    gerçek SNR'yi olduğundan düşük gösterir. Raporda bu tanımı açıkça yazın."""
    n = len(y) // frame
    frames = y[: n * frame].reshape(n, frame).astype(np.float64)
    p = (frames ** 2).mean(axis=1)
    if p.max() <= 0:
        return 0.0
    thr = p.max() * 10 ** (rel_db / 10)
    return float(p[p >= thr].mean())


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float, rng=None, return_parts=False):
    """signal + k*noise; k, 10*log10(P_sinyal / P_gurultu) = snr_db olacak şekilde seçilir.
    Karışım 1'i aşarsa ikisi birlikte ölçeklenir (SNR değişmez)."""
    rng = rng or np.random.default_rng(C.SEED)
    n = len(signal)
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))))
    start = rng.integers(0, len(noise) - n + 1)
    noise = noise[start:start + n].astype(np.float64)
    ps = active_power(signal)
    pn = float((noise ** 2).mean()) + 1e-12
    k = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    sig_part, noise_part = signal.astype(np.float64), k * noise
    mix = sig_part + noise_part
    g = 1 / max(1.0, float(np.max(np.abs(mix))))
    if return_parts:
        return (g * mix).astype(np.float32), g * sig_part, g * noise_part
    return (g * mix).astype(np.float32)


def measured_snr(sig_part: np.ndarray, noise_part: np.ndarray) -> float:
    """FG-5 doğrulaması: mix_at_snr(..., return_parts=True) bileşenlerinden gerçek SNR."""
    return 10 * np.log10(active_power(sig_part) / ((noise_part ** 2).mean() + 1e-12))
