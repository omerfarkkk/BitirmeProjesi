"""Veri Yönetimi ve ön işleme testleri (R2, R3, R4).  Çalıştırma:  pytest -q"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import data_manager as D


def _csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_fsd50k_label_rules():
    assert D.fsd50k_label({"Gunshot_and_gunfire", "Explosion"}) == ("silah", "silah")
    assert D.fsd50k_label({"Screaming", "Gunshot_and_gunfire"}) == (None, None)   # belirsiz
    assert D.fsd50k_label({"Fireworks", "Explosion"}) == ("normal", "Fireworks")  # havai fişek normal
    assert D.fsd50k_label({"Laughter", "Shout"}) == (None, None)                  # dışlanan etiket
    assert D.fsd50k_label({"Music"}) == (None, None)


def test_equal_quota():
    assert D._equal_quota({"a": 5, "b": 100, "c": 100}, 65) == {"a": 5, "b": 30, "c": 30}


def test_cap_normal_keeps_subclasses_balanced():
    rows = [dict(label="normal", source="us8k", subclass=s, path=f"{s}{i}")
            for s, n in [("drilling", 500), ("dog_bark", 500), ("car_horn", 10)] for i in range(n)]
    rows += [dict(label="normal", source="esc50", subclass="fireworks", path=f"f{i}") for i in range(40)]
    rows += [dict(label="silah", source="us8k", subclass="silah", path=f"g{i}") for i in range(7)]
    out = D.cap_normal(pd.DataFrame(rows), {"us8k": 90, "esc50": None})
    n = out[out.label == "normal"].groupby(["source", "subclass"]).size().to_dict()
    assert n == {("esc50", "fireworks"): 40, ("us8k", "car_horn"): 10,
                 ("us8k", "dog_bark"): 40, ("us8k", "drilling"): 40}
    assert (out.label == "silah").sum() == 7


@pytest.fixture
def fake_raw(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    monkeypatch.setattr(C, "RAW_DIR", raw)
    monkeypatch.setattr(C, "NOISE_DIR", raw / "noise")
    monkeypatch.setattr(C, "META_DIR", tmp_path / "meta")
    monkeypatch.setattr(C, "N_FOLDS", 2)
    monkeypatch.setattr(C, "NORMAL_CAP", {})
    _csv(raw / "ESC-50/meta/esc50.csv", ["filename", "fold", "target", "category", "esc10", "src_file", "take"],
         [[f"1-{100 + i}-A-39.wav", 1, 39, "glass_breaking", False, 100 + i, "A"] for i in range(4)]
         + [[f"1-{200 + i}-A-26.wav", 1, 26, "laughing", False, 200 + i, "A"] for i in range(4)])
    _csv(raw / "UrbanSound8K/metadata/UrbanSound8K.csv",
         ["slice_file_name", "fsID", "start", "end", "salience", "fold", "classID", "class"],
         [[f"{300 + i}-6-0-0.wav", 300 + i, 0, 1, 1, 1, 6, "gun_shot"] for i in range(4)])
    gt = raw / "FSD50K/FSD50K.ground_truth"
    _csv(gt / "dev.csv", ["fname", "labels", "mids", "split"],
         [[500 + i, "Screaming,Human_voice", "x", "train"] for i in range(4)]
         + [[600, "Fireworks,Explosion", "x", "train"],        # indirildi -> normal
            [601, "Door,Slam", "x", "train"],                 # indirilmedi -> atlanır
            [602, "Screaming,Gunshot_and_gunfire", "x", "val"]])  # belirsiz -> atlanır
    _csv(gt / "eval.csv", ["fname", "labels", "mids"], [])
    audio = raw / "FSD50K/FSD50K.dev_audio"
    audio.mkdir(parents=True)
    for f in [500, 501, 502, 503, 600]:
        (audio / f"{f}.wav").touch()
    (raw / "noise").mkdir()
    (raw / "noise" / "sokak.wav").touch()
    return raw


def test_build_relative_paths_and_fsd_selection(fake_raw):
    meta = D.build()
    assert set(meta.loc[meta.source == "fsd50k", "orig_label"]) == {"Screaming,Human_voice", "Fireworks,Explosion"}
    saved = pd.read_csv(C.META_DIR / "metadata.csv")
    assert not any(p.startswith("/") for p in saved["path"])          # göreli yol
    loaded = D.load_meta()
    assert all(str(fake_raw) in p for p in loaded["path"])            # tam yola çevrildi
    D.check_no_leakage(loaded)


def test_noise_pool_relative_and_rebuilt(fake_raw):
    D.build()
    saved = pd.read_csv(C.META_DIR / "noise_pool.csv")["path"].tolist()
    assert saved == ["noise/sokak.wav"]                                # göreli, sıralı
    assert D.load_noise_pool() == [str(fake_raw / "noise" / "sokak.wav")]
    (C.META_DIR / "noise_pool.csv").unlink()                            # data_manager atlanmışsa
    assert D.load_noise_pool() == [str(fake_raw / "noise" / "sokak.wav")]


def test_clip_durations_cached(fake_raw, tmp_path):
    import soundfile as sf
    D.build()
    meta = D.load_meta()
    for p in meta["path"]:                                   # dosyaları gerçek WAV yap
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.zeros(int(C.SR * 1.5), np.float32), C.SR)
    d = D.clip_durations(meta)
    assert np.allclose(d, 1.5) and (C.META_DIR / "sureler.csv").exists()
    saved = pd.read_csv(C.META_DIR / "sureler.csv")
    assert not any(str(x).startswith("/") for x in saved["path"])     # göreli yol
    assert np.allclose(D.clip_durations(meta), 1.5)                  # önbellekten


def test_fast_fix_length_matches_convolution():
    pytest.importorskip("librosa")
    from src.preprocess import fix_length

    rng = np.random.default_rng(0)
    for sec in [3, 7, 12]:
        y = rng.standard_normal(C.SR * sec).astype(np.float32)
        energy = np.convolve(y.astype(np.float64) ** 2, np.ones(C.CLIP_SAMPLES), mode="valid")[::C.HOP]
        start = int(np.argmax(energy)) * C.HOP
        assert np.array_equal(fix_length(y), y[start:start + C.CLIP_SAMPLES])
