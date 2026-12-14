"""Sınıflandırma Modülü - prototipin çekirdeği (FG-4).
Eğitimle AYNI ön işleme ve öznitelik kodunu kullanır (BK-11 tutarlılığı).

  python -m src.classify ornek.wav --model cnn
"""
import argparse
import time

import joblib
import numpy as np
import torch

from . import config as C
from .features import logmel, mfcc_vector
from .preprocess import preprocess


class Classifier:
    def __init__(self, model: str = "cnn", path=None):
        self.kind = model
        if model == "svm":
            p = path or _pick(["svm_final.joblib", "svm_fold0.joblib"])
            self.model = joblib.load(p)
        else:
            from .train_cnn import load_model
            p = path or _pick(["cnn_final.pt", "cnn_fold0.pt"])
            self.model, self.info = load_model(p)
        self.path = p
        # Prototip, modelin eğitildiği dolguyla AYNI ön işlemeyi kullanır (BK-11 tutarlılığı)
        from .utils import model_pad
        self.pad = model_pad(self.model if model == "svm" else self.info)

    def predict(self, audio_file):
        t0 = time.perf_counter()
        y = preprocess(audio_file, pad=self.pad)
        if self.kind == "svm":
            probs = self.model.predict_proba(mfcc_vector(y)[None])[0]
            # SVC sınıf sırası: model.classes_ (0..3)
            full = np.zeros(len(C.CLASSES)); full[self.model.classes_] = probs; probs = full
        else:
            x = (logmel(y) - self.info["mean"]) / self.info["std"]
            with torch.no_grad():
                logits = self.model(torch.from_numpy(x[None, None].astype(np.float32)))
            probs = torch.softmax(logits, 1)[0].numpy()
        return {
            "probs": {c: float(p) for c, p in zip(C.CLASSES, probs)},
            "label": C.CLASSES[int(np.argmax(probs))],
            "seconds": time.perf_counter() - t0,
            "waveform": y,
        }


def _pick(names):
    for n in names:
        if (C.MODELS_DIR / n).exists():
            return C.MODELS_DIR / n
    raise FileNotFoundError(f"Model bulunamadi: {names} (models/ klasoru)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--model", choices=["svm", "cnn"], default="cnn")
    a = ap.parse_args()
    r = Classifier(a.model).predict(a.wav)
    print(f"Tahmin: {r['label']}  ({r['seconds'] * 1000:.0f} ms)")
    for c, p in sorted(r["probs"].items(), key=lambda kv: -kv[1]):
        print(f"  {c:7s} {p:.3f}")
