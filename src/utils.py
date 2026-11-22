"""Ortak yardımcılar: tohum sabitleme (FOG-2) ve metrikler (FG-6)."""
import json
import os
import random

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from . import config as C


def set_seed(seed: int = C.SEED):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def compute_metrics(y_true, y_pred) -> dict:
    labels = list(range(len(C.CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n_idx = C.CLASS_TO_IDX["normal"]
    normal_total = cm[n_idx].sum()
    false_alarm = (normal_total - cm[n_idx, n_idx]) / normal_total if normal_total else float("nan")
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "normal_false_alarm": float(false_alarm),          # BK-5
        "confusion_matrix": cm.tolist(),
    }
    for i, c in enumerate(C.CLASSES):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = float(p[i]), float(r[i]), float(f[i])
    return out


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
