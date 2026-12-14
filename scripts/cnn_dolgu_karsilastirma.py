"""CNN için kısa klip dolgu karşılaştırması: sessizlik (zero) ve tekrar (repeat).
scripts/dolgu_karsilastirma.py'nin (SVM) CNN karşılığı; aynı 5 kat, aynı üç koşul, aynı tablo düzeni:
  1. zero         : sessizlik dolgulu log-Mel ile eğit + test et (mevcut yöntem)
  2. repeat       : tekrar dolgulu log-Mel ile eğit + test et
  3. zero->repeat : zero ile eğitilen modeli tekrar dolgulu test klipleriyle dene (kısayol testi)
Erken durdurma ve en iyi epoch doğrulama katında seçilir; test katı yalnızca son ölçümde kullanılır.
Ayrıca rapor için eğitim eğrisi şekli (kayıp ve doğrulama makro F1) üretilir.

Her (dolgu, tur) eğitimi bitince sonucu kaydedilir; Colab oturumu koparsa aynı komut
kaldığı yerden devam eder.

  python scripts/cnn_dolgu_karsilastirma.py               # -> results/cnn_dolgu_karsilastirma/
  python scripts/cnn_dolgu_karsilastirma.py --epochs 10   # hızlı deneme
GPU önerilir (Colab: Çalışma zamanı -> Çalışma zamanı türünü değiştir -> T4 GPU).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dolgu_karsilastirma import CLASS_TR, durations, row  # noqa: E402  (SVM betiğiyle aynı ölçüm)
from src import config as C  # noqa: E402
from src.data_manager import load_meta, split_indices  # noqa: E402
from src.features import build_cache  # noqa: E402
from src.train_cnn import DEVICE, fit, normalize, predict_logits  # noqa: E402
from src.utils import load_json, save_json, set_seed  # noqa: E402

OUT = C.RESULTS_DIR / "cnn_dolgu_karsilastirma"
ORDER = ["zero", "repeat", "zero->repeat"]
LEGEND = {"zero": "Sessizlik dolgusu", "repeat": "Tekrar dolgusu", "zero->repeat": "Sessizlikle eğit, tekrarla test"}


def run_fold(k, meta, y, L, padded, epochs, lr):
    """Bir turda iki modeli eğitir, üç koşulda test eder. Sonuç diske yazılır (devam edebilmek için)."""
    done = OUT / "turlar" / f"tur{k}.json"
    ayar = {"epochs": epochs, "lr": lr, "augment": C.CNN_AUGMENT}
    if done.exists():
        old = load_json(done)
        if old.get("ayar") == ayar:
            print(f"tur {k}: ayni ayarlarla daha once tamamlanmis, atlandi")
            return old
        print(f"tur {k}: onceki sonuc farkli ayarlarla ({old.get('ayar')}), yeniden egitiliyor")
    tr, va, te = split_indices(meta, k)
    rows, hist = [], {}
    models = {}
    for mode in ["zero", "repeat"]:
        set_seed()
        print(f"[CNN] tur {k}, dolgu={mode}, egitim={len(tr)} dogrulama={len(va)} cihaz={DEVICE}")
        model, info = fit(L[mode][tr], y[tr], L[mode][va], y[va], epochs=epochs, lr=lr)
        models[mode] = (model, info)
        hist[mode] = info["history"]
    for cond in ORDER:
        train_mode, test_mode = ("zero", "repeat") if cond == "zero->repeat" else (cond, cond)
        model, info = models[train_mode]
        X = normalize(L[test_mode][te], info["mean"], info["std"])   # eğitimdeki istatistiklerle
        pred = predict_logits(model, X).argmax(1)
        rows.append(row(cond, k, y[te], pred, padded[te], {"best_epoch": info["best_epoch"]}))
    res = {"rows": rows, "history": hist, "ayar": ayar}
    save_json(res, done)
    print(f"tur {k}: makro F1 " + " ".join(f"{r['kosul']}={r['macro_f1']:.3f}" for r in rows))
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def summarize(df, padded_total, n):
    cols = ["accuracy", "macro_f1"] + [f"f1_{c}" for c in C.CLASSES] + \
           ["normal_false_alarm", "dogruluk_dolgulu", "dogruluk_dolgusuz"]
    g = df.groupby("kosul")[cols]
    # Tek tur (hızlı deneme) iken std tanımsızdır -> 0 yazılır
    mean, std = g.mean().loc[ORDER] * 100, g.std().loc[ORDER].fillna(0) * 100
    summ = mean.apply(lambda col: col.map(lambda v: f"{v:.1f}")) + " ± " + std.apply(lambda col: col.map(lambda v: f"{v:.1f}"))
    summ.to_csv(OUT / "ozet.csv")
    names = {"accuracy": "Doğruluk", "macro_f1": "Makro F1", "normal_false_alarm": "Yanlış alarm (normal)",
             "dogruluk_dolgulu": "Doğruluk: dolgulu klipler", "dogruluk_dolgusuz": "Doğruluk: dolgusuz klipler",
             **{f"f1_{c}": f"F1 {CLASS_TR[c]}" for c in C.CLASSES}}
    lines = ["# Dolgu yöntemi karşılaştırması (CNN, temiz veri, % ortalama ± std)\n",
             f"Tamamlanan tur: {df['tur'].nunique()} / {C.N_FOLDS}. "
             f"Dolgulu (2 sn'den kısa) klip: {padded_total} / {n}\n",
             "| Ölçüt | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
    for c in cols:
        lines.append(f"| {names[c]} | " + " | ".join(summ.loc[o, c] for o in ORDER) + " |")
    m = df.groupby("kosul")["macro_f1"].mean()
    lines += ["", "## Yorum için sayılar",
              f"- repeat − zero (makro F1): {100 * (m['repeat'] - m['zero']):+.1f} puan",
              f"- zero modelinin tekrar dolgulu testte kaybı: {100 * (m['zero->repeat'] - m['zero']):+.1f} puan "
              "(büyük düşüş = model sessizlik ipucuna dayanıyor)",
              f"- Seçilen epoch (ortalama): {df.groupby('kosul')['best_epoch'].mean().round(1).to_dict()}"]
    (OUT / "ozet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # Şekil 1: sınıf bazında F1 (SVM şekliyle aynı düzen -> raporda yan yana konabilir)
    keys = [f"f1_{c}" for c in C.CLASSES] + ["macro_f1"]
    labels = [CLASS_TR[c] for c in C.CLASSES] + ["Makro F1"]
    mean = df.groupby("kosul")[keys].mean().loc[ORDER] * 100
    std = df.groupby("kosul")[keys].std().loc[ORDER].fillna(0) * 100
    x, w = np.arange(len(keys)), 0.27
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    for i, o in enumerate(ORDER):
        ax.bar(x + (i - 1) * w, mean.loc[o], w, yerr=std.loc[o], capsize=2, label=LEGEND[o])
    ax.set_xticks(x, labels); ax.set_ylabel("F1 (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "sekil_cnn_dolgu_karsilastirma.png", dpi=200); plt.close(fig)


def plot_history(hist):
    """Tur 0'ın eğitim eğrisi: eğitim kaybı ve doğrulama makro F1, iki dolgu yöntemi."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for mode, h in hist.items():
        ep = [r["epoch"] for r in h]
        a1.plot(ep, [r["train_loss"] for r in h], label=LEGEND[mode])
        a2.plot(ep, [100 * r["val_macro_f1"] for r in h], label=LEGEND[mode])
    a1.set_xlabel("Epoch"); a1.set_ylabel("Eğitim kaybı"); a1.grid(alpha=0.3)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Doğrulama makro F1 (%)"); a2.grid(alpha=0.3); a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle("CNN eğitim eğrisi (tur 0)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "sekil_cnn_egitim_egrisi.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
    a = ap.parse_args()
    set_seed()
    (OUT / "turlar").mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    y = meta["label"].map(C.CLASS_TO_IDX).to_numpy()
    padded = durations(meta) < C.CLIP_SECONDS
    # SVM betiğiyle AYNI önbellek adları: orada üretildiyse burada yeniden hesaplanmaz.
    _, Lz = build_cache(meta, "clean", pad="zero")
    _, Lr = build_cache(meta, "clean_repeat", pad="repeat")
    L = {"zero": Lz, "repeat": Lr}

    results = [run_fold(k, meta, y, L, padded, a.epochs, a.lr) for k in a.folds]
    df = pd.DataFrame([r for res in results for r in res["rows"]])
    df.to_csv(OUT / "per_fold.csv", index=False)
    summarize(df, int(padded.sum()), len(meta))
    plot_history(results[0]["history"])
    print(f"\nTamamlandi -> {OUT}")


if __name__ == "__main__":
    main()
