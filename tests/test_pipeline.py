"""Raporun 'Nasıl doğrulanacak' sütunundaki kontroller.  Çalıştırma:  pytest -q"""
import io

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src import config as C
from src.features import LOGMEL_SHAPE, MFCC_DIM, logmel, mfcc_vector
from src.noise import measured_snr, mix_at_snr
from src.preprocess import fix_length, pad_to, preprocess
from src.utils import compute_metrics


def wav_bytes(sr, seconds, channels):
    t = np.arange(int(sr * seconds)) / sr
    y = 0.5 * np.sin(2 * np.pi * 440 * t)
    if channels == 2:
        y = np.stack([y, y * 0.5], 1)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf


@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000])
@pytest.mark.parametrize("ch", [1, 2])
@pytest.mark.parametrize("sec", [0.5, 2.0, 10.0])
def test_fg1_fg2_any_format_to_16k_mono_2s(sr, ch, sec):          # FG-1, FG-2, BK-10
    y = preprocess(wav_bytes(sr, sec, ch))
    assert y.ndim == 1 and len(y) == C.CLIP_SAMPLES and np.isfinite(y).all()


def test_fix_length_keeps_loudest_window():
    y = np.zeros(C.SR * 6, np.float32)
    y[C.SR * 4: C.SR * 4 + 800] = 1.0                               # olay 4. saniyede
    out = fix_length(y)
    assert out.sum() == pytest.approx(800)                          # olay kırpılmamış


def test_pad_modes():
    y = np.arange(1, 4, dtype=np.float32)                          # [1, 2, 3]
    assert pad_to(y, 7, "zero").tolist() == [1, 2, 3, 0, 0, 0, 0]
    assert pad_to(y, 7, "repeat").tolist() == [1, 2, 3, 1, 2, 3, 1]
    assert pad_to(np.zeros(0, np.float32), 4, "repeat").tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError):
        pad_to(y, 7, "yansit")


@pytest.mark.parametrize("mode", ["zero", "repeat"])
def test_fix_length_short_clip_modes(mode):
    y = np.ones(C.SR // 2, np.float32)                              # 0,5 sn
    out = fix_length(y, pad=mode)
    assert len(out) == C.CLIP_SAMPLES
    assert (out == 0).sum() == (C.CLIP_SAMPLES - len(y) if mode == "zero" else 0)


def test_fg3_feature_shapes():                                     # FG-3
    y = np.random.default_rng(0).standard_normal(C.CLIP_SAMPLES).astype(np.float32) * 0.1
    assert mfcc_vector(y).shape == (MFCC_DIM,)
    assert logmel(y).shape == LOGMEL_SHAPE


@pytest.mark.parametrize("snr", [20, 10, 0])
def test_fg5_snr_is_correct(snr):                                  # FG-5
    rng = np.random.default_rng(1)
    s = np.zeros(C.CLIP_SAMPLES, np.float32)
    s[: C.SR // 2] = 0.3 * rng.standard_normal(C.SR // 2)           # kısa olay + sessizlik
    n = rng.standard_normal(C.SR * 3).astype(np.float32)
    mix, sp, npart = mix_at_snr(s, n, snr, rng, return_parts=True)
    assert np.abs(mix).max() <= 1.0
    assert np.allclose(mix, sp + npart, atol=1e-5)
    assert measured_snr(sp, npart) == pytest.approx(snr, abs=0.1)


def test_fg6_metrics_match_sklearn():                              # FG-6
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    m = compute_metrics(yt, yp)
    assert m["macro_f1"] == pytest.approx(f1_score(yt, yp, average="macro"))
    assert np.array(m["confusion_matrix"]).sum() == 200


def test_no_leakage_in_folds():                                    # R3
    from src.data_manager import check_no_leakage
    p = C.META_DIR / "metadata.csv"
    if not p.exists():
        pytest.skip("metadata.csv yok")
    check_no_leakage(pd.read_csv(p))


def test_cache_tag_includes_pad():
    from src.features import cache_tag
    assert cache_tag("clean", "zero") == "clean"              # ilk önbelleklerle uyumlu
    assert cache_tag("clean", "repeat") == "clean_repeat"
    assert cache_tag("clean_repeat", "repeat") == "clean_repeat"
    assert cache_tag("snr10", "repeat") == "snr10_repeat"


def test_model_pad_mismatch_stops():
    from src.utils import check_pad, model_pad
    class M: pass
    old = M()                                                   # pad_mode_ yok -> eski (zero) model
    assert model_pad(old) == "zero" and model_pad({"pad": "repeat"}) == "repeat"
    check_pad({"pad": C.PAD_MODE}, "x")
    other = "zero" if C.PAD_MODE != "zero" else "repeat"
    with pytest.raises(SystemExit):
        check_pad({"pad": other}, "x")
