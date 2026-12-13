"""Kısa klip dolgu yöntemi karşılaştırması: sessizlik (zero) ve tekrar (repeat).

Neden: 2 sn'den kısa klipler sona sessizlik eklenerek tamamlanıyor. Veri analizine göre sessizlik
eklenen klip oranı sınıflar arasında çok farklı (silah %54, cam/çığlık ~%38, normal %14). Model sesin
kendisi yerine "sonda sessizlik var mı" ipucunu öğrenebilir; gerçek kayıtlarda böyle bir sessizlik yok.

Ne yapar (SVM, temiz veri, aynı 5 kat ve aynı hiperparametre ızgarası):
  1. zero    : sessizlik dolgulu özniteliklerle eğit + test et (mevcut yöntem)
  2. repeat  : tekrar dolgulu özniteliklerle eğit + test et
  3. zero->repeat : zero ile eğitilen modeli tekrar dolgulu test klipleriyle dene.
     Model sessizliğe dayanıyorsa burada başarı belirgin düşer (kısayol testi).
Her durumda sonuçlar dolgu yapılan ve yapılmayan test klipleri için ayrıca verilir.
Test katı yalnızca son ölçümde kullanılır; hiperparametre doğrulama katında seçilir.

  python scripts/dolgu_karsilastirma.py          # -> results/dolgu_karsilastirma/
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src import config as C  # noqa: E402
from src.data_manager import load_meta, split_indices  # noqa: E402
from src.features import build_cache  # noqa: E402
from src.train_svm import GRID, make_model  # noqa: E402
from src.utils import compute_metrics, set_seed  # noqa: E402

OUT = C.RESULTS_DIR / "dolgu_karsilastirma"
CLASS_TR = {"silah": "Silah", "cam": "Cam", "ciglik": "Çığlık", "normal": "Normal"}


def durations(meta):
    """Ham kayıt süreleri (sn). Yalnızca dosya başlığı okunur, hızlıdır."""
    out = np.empty(len(meta))
    for i, p in enumerate(meta["path"]):
        info = sf.info(p)
        out[i] = info.frames / info.samplerate
    return out


def fit_on_val(X, y, tr, va):
    best = (-1.0, None, None)
    for Cval, gamma in itertools.product(GRID["C"], GRID["gamma"]):
        m = make_model(Cval, gamma).fit(X[tr], y[tr])
        f1 = f1_score(y[va], m.predict(X[va]), average="macro")
        if f1 > best[0]:
            best = (f1, {"C": Cval, "gamma": gamma}, m)
    return best


def row(cond, k, y_true, y_pred, padded, params):
    r = {"kosul": cond, "tur": k, **params}
    m = compute_metrics(y_true, y_pred)
    r.update({key: v for key, v in m.items() if key != "confusion_matrix"})
    for name, mask in [("dolgulu", padded), ("dolgusuz", ~padded)]:
        r[f"dogruluk_{name}"] = float((y_true[mask] == y_pred[mask]).mean()) if mask.any() else np.nan
        r[f"n_{name}"] = int(mask.sum())
    return r


def main():
    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    y = meta["label"].map(C.CLASS_TO_IDX).to_numpy()
    padded = durations(meta) < C.CLIP_SECONDS

    print("Oznitelikler: sessizlik dolgusu (zero)")
    Xz, _ = build_cache(meta, "clean", pad="zero")
    print("Oznitelikler: tekrar dolgusu (repeat) - ilk seferde Drive'dan okunur, 15-40 dk surebilir")
    Xr, _ = build_cache(meta, "clean_repeat", pad="repeat")

    rows = []
    for k in range(C.N_FOLDS):
        tr, va, te = split_indices(meta, k)
        f1z, pz, mz = fit_on_val(Xz, y, tr, va)
        f1r, pr, mr = fit_on_val(Xr, y, tr, va)
        rows.append(row("zero", k, y[te], mz.predict(Xz[te]), padded[te], pz))
        rows.append(row("repeat", k, y[te], mr.predict(Xr[te]), padded[te], pr))
        rows.append(row("zero->repeat", k, y[te], mz.predict(Xr[te]), padded[te], pz))
        print(f"tur {k}: makro F1 zero={rows[-3]['macro_f1']:.3f} repeat={rows[-2]['macro_f1']:.3f} "
              f"zero->repeat={rows[-1]['macro_f1']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_fold.csv", index=False)

    cols = ["accuracy", "macro_f1"] + [f"f1_{c}" for c in C.CLASSES] + \
           ["normal_false_alarm", "dogruluk_dolgulu", "dogruluk_dolgusuz"]
    order = ["zero", "repeat", "zero->repeat"]
    g = df.groupby("kosul")[cols]
    summ = (g.mean().loc[order] * 100).round(1).astype(str) + " ± " + (g.std().loc[order] * 100).round(1).astype(str)
    summ.to_csv(OUT / "ozet.csv")

    names = {"accuracy": "Doğruluk", "macro_f1": "Makro F1", "normal_false_alarm": "Yanlış alarm (normal)",
             "dogruluk_dolgulu": "Doğruluk: dolgulu klipler", "dogruluk_dolgusuz": "Doğruluk: dolgusuz klipler",
             **{f"f1_{c}": f"F1 {CLASS_TR[c]}" for c in C.CLASSES}}
    lines = ["# Dolgu yöntemi karşılaştırması (SVM, temiz veri, 5 tur, % ortalama ± std)\n",
             f"Dolgulu (2 sn'den kısa) klip: {padded.sum()} / {len(meta)}\n",
             "| Ölçüt | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for c in cols:
        lines.append(f"| {names[c]} | " + " | ".join(summ.loc[o, c] for o in order) + " |")
    m = df.groupby("kosul")["macro_f1"].mean()
    lines += ["", "## Yorum için sayılar",
              f"- repeat − zero (makro F1): {100 * (m['repeat'] - m['zero']):+.1f} puan",
              f"- zero modelinin tekrar dolgulu testte kaybı: {100 * (m['zero->repeat'] - m['zero']):+.1f} puan "
              "(büyük düşüş = model sessizlik ipucuna dayanıyor)"]
    (OUT / "ozet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Şekil: sınıf bazında F1 ve makro F1
    keys = [f"f1_{c}" for c in C.CLASSES] + ["macro_f1"]
    labels = [CLASS_TR[c] for c in C.CLASSES] + ["Makro F1"]
    mean = df.groupby("kosul")[keys].mean().loc[order] * 100
    std = df.groupby("kosul")[keys].std().loc[order] * 100
    x = np.arange(len(keys))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    legend = {"zero": "Sessizlik dolgusu", "repeat": "Tekrar dolgusu", "zero->repeat": "Sessizlikle eğit, tekrarla test"}
    for i, o in enumerate(order):
        ax.bar(x + (i - 1) * w, mean.loc[o], w, yerr=std.loc[o], capsize=2, label=legend[o])
    ax.set_xticks(x, labels)
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "sekil_dolgu_karsilastirma.png", dpi=200)
    print("\n".join(lines))
    print(f"\nTamamlandi -> {OUT}")


if __name__ == "__main__":
    main()
