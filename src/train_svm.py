"""Model Eğitimi Modülü - SVM (MFCC).
Her tur: eğitim katlarında eğit, doğrulama katında makro F1 ile hiperparametre seç.
Test katına BURADA hiç dokunulmaz (o iş evaluate.py'nin).

  python -m src.train_svm            # 5 tur
  python -m src.train_svm --final    # seçilen parametrelerle tüm veride nihai model (prototip için)
"""
import argparse
import itertools
from collections import Counter

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C
from .data_manager import load_meta, split_indices
from .features import build_cache
from .utils import load_json, save_json, set_seed

GRID = {"C": [0.1, 1, 10, 100], "gamma": ["scale", 1e-3, 1e-2, 1e-1]}


def make_model(Cval, gamma):
    # Ölçekleyici pipeline içinde -> sadece eğitim verisinden öğrenir (sızıntı yok).
    # Kalibrasyon: arayüzdeki güven skoru (olasılık) için. Tahmin yine SVM karar sınırından gelir.
    svc = SVC(C=Cval, gamma=gamma, kernel="rbf", class_weight="balanced", random_state=C.SEED)
    return make_pipeline(StandardScaler(),
                         CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False))


def run_fold(k, X, y, meta):
    tr, va, _ = split_indices(meta, k)
    best = (-1, None, None)
    for Cval, gamma in itertools.product(GRID["C"], GRID["gamma"]):
        m = make_model(Cval, gamma).fit(X[tr], y[tr])
        f1 = f1_score(y[va], m.predict(X[va]), average="macro")
        if f1 > best[0]:
            best = (f1, {"C": Cval, "gamma": gamma}, m)
    f1, params, model = best
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.pad_mode_ = C.PAD_MODE          # hangi dolguyla eğitildiği modelle birlikte saklanır
    joblib.dump(model, C.MODELS_DIR / f"svm_fold{k}.joblib")
    save_json({"fold": k, "val_macro_f1": f1, "pad": C.PAD_MODE, **params},
              C.RESULTS_DIR / f"svm_fold{k}_train.json")
    print(f"[SVM] tur {k}: dogrulama makro F1={f1:.4f} {params}")


def train_final(X, y):
    picks = [load_json(C.RESULTS_DIR / f"svm_fold{k}_train.json") for k in range(C.N_FOLDS)]
    params = Counter((p["C"], p["gamma"]) for p in picks).most_common(1)[0][0]
    model = make_model(*params).fit(X, y)
    model.pad_mode_ = C.PAD_MODE
    joblib.dump(model, C.MODELS_DIR / "svm_final.joblib")
    print(f"[SVM] nihai model kaydedildi, parametreler C={params[0]} gamma={params[1]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
    a = ap.parse_args()
    set_seed()
    meta = load_meta()
    X, _ = build_cache(meta, "clean")
    y = meta["label"].map(C.CLASS_TO_IDX).to_numpy()
    if a.final:
        train_final(X, y)
    else:
        for k in a.folds:
            run_fold(k, X, y, meta)
