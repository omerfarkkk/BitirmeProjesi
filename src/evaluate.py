"""Değerlendirme Modülü. Sadece nihai raporlama için; model seçiminde rol almaz.
Her modelin her turdaki test katını temiz / 20 dB / 10 dB koşullarında çalıştırır,
ortalama ± std tablosu, karışıklık matrisleri, SNR-F1 grafiği ve başarı kriteri kontrolü üretir.

  python -m src.evaluate
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .data_manager import clip_durations, load_meta, load_noise_pool, split_indices
from .features import build_cache
from .noise import mix_at_snr
from .preprocess import load_audio
from .train_cnn import load_model, normalize, predict_logits
from .utils import check_pad, compute_metrics, set_seed

_noise_cache = {}


def _noise_audio(path):
    if path not in _noise_cache:
        _noise_cache[path] = load_audio(path)
    return _noise_cache[path]


def noise_transform(snr, noise_paths):
    """Her kayda deterministik olarak (tohum + satır no) bir gürültü dosyası ve başlangıç noktası atanır.
    Böylece SVM ve CNN AYNI gürültülü kayıtlarla test edilir ve deney tekrarlanabilir."""
    def f(y, row):
        rng = np.random.default_rng(C.SEED * 1000 + row.Index)
        noise = _noise_audio(noise_paths[rng.integers(len(noise_paths))])
        return mix_at_snr(y, noise, snr, rng)
    return f


def features_for(meta, snr, noise_paths):
    if snr is None:
        return build_cache(meta, "clean")
    return build_cache(meta, f"snr{snr}", transform=noise_transform(snr, noise_paths))


def main():
    set_seed()
    meta = load_meta()
    y = meta["label"].map(C.CLASS_TO_IDX).to_numpy()
    noise_paths = load_noise_pool()
    # Kısa (2 sn'den kısa) klipler dolgu alır. Gerçek kullanıma en yakın ölçü dolgusuz kliplerdeki doğruluktur.
    padded = (clip_durations(meta) < C.CLIP_SECONDS).to_numpy()
    rows = []
    for snr in C.SNR_CONDITIONS:
        if snr is not None and not noise_paths:
            print("Gurultu havuzu bos, gurultu deneyleri atlandi."); continue
        M, L = features_for(meta, snr, noise_paths)
        cond = "temiz" if snr is None else f"{snr}dB"
        for model_name in ["svm", "cnn"]:
            for k in range(C.N_FOLDS):
                _, _, te = split_indices(meta, k)
                if model_name == "svm":
                    p = C.MODELS_DIR / f"svm_fold{k}.joblib"
                    if not p.exists(): continue
                    svm = joblib.load(p)
                    check_pad(svm, p)
                    pred = svm.predict(M[te])
                else:
                    p = C.MODELS_DIR / f"cnn_fold{k}.pt"
                    if not p.exists(): continue
                    m, info = load_model(p)
                    check_pad(info, p)
                    pred = predict_logits(m, normalize(L[te], info["mean"], info["std"])).argmax(1)
                met = compute_metrics(y[te], pred)
                for name, mask in [("dolgulu", padded[te]), ("dolgusuz", ~padded[te])]:
                    met[f"dogruluk_{name}"] = float((y[te][mask] == pred[mask]).mean()) if mask.any() else float("nan")
                rows.append({"model": model_name, "condition": cond, "fold": k, **met})
                print(f"{model_name:3s} {cond:6s} tur{k}: acc={met['accuracy']:.3f} makroF1={met['macro_f1']:.3f}")

    if not rows:
        raise SystemExit("Degerlendirilecek model yok. Once train_svm / train_cnn calistirin.")
    df = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.drop(columns="confusion_matrix").to_csv(C.RESULTS_DIR / "per_fold.csv", index=False)
    summarize(df)


def summarize(df):
    num = [c for c in df.columns if c not in ("model", "condition", "fold", "confusion_matrix")]
    order = {"temiz": 0, "20dB": 1, "10dB": 2}
    g = df.groupby(["model", "condition"])[num]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()   # örneklem std (raporla aynı)
    summary = summary.sort_values(["model", "condition"], key=lambda s: s.map(order) if s.name == "condition" else s)
    summary.to_csv(C.RESULTS_DIR / "summary.csv", index=False)

    # Okunabilir tablo: ortalama ± std
    lines = ["| Model | Kosul | Dogruluk | Dogruluk (dolgusuz) | Makro F1 | " + " | ".join(f"Duyarlilik {c}" for c in C.DANGER_CLASSES) + " | Normal->tehlike |",
             "|" + "---|" * (6 + len(C.DANGER_CLASSES))]
    for _, r in summary.iterrows():
        cell = lambda m: f"{100 * r[m + '_mean']:.1f} ± {100 * r[m + '_std']:.1f}"
        lines.append(f"| {r.model.upper()} | {r.condition} | {cell('accuracy')} | {cell('dogruluk_dolgusuz')} | {cell('macro_f1')} | "
                     + " | ".join(cell(f"recall_{c}") for c in C.DANGER_CLASSES)
                     + f" | {cell('normal_false_alarm')} |")
    table = "\n".join(lines)

    # Karışıklık matrisleri (5 test katının toplamı)
    for (m, cond), sub in df.groupby(["model", "condition"]):
        cm = np.sum([np.array(x) for x in sub["confusion_matrix"]], axis=0)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(C.CLASSES)):
            for j in range(len(C.CLASSES)):
                ax.text(j, i, f"{cm[i, j]}\n{100 * cmn[i, j]:.0f}%", ha="center", va="center",
                        fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(4), C.CLASSES); ax.set_yticks(range(4), C.CLASSES)
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek"); ax.set_title(f"{m.upper()} - {cond}")
        fig.tight_layout(); fig.savefig(C.RESULTS_DIR / f"cm_{m}_{cond}.png", dpi=150); plt.close(fig)

    # SNR - makro F1 grafiği (BK-8)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m, sub in summary.groupby("model"):
        sub = sub.sort_values("condition", key=lambda s: s.map(order))
        ax.errorbar(sub["condition"], 100 * sub["macro_f1_mean"], yerr=100 * sub["macro_f1_std"],
                    marker="o", capsize=4, label=m.upper())
    ax.set_ylabel("Makro F1 (%)"); ax.set_xlabel("Test kosulu"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / "snr_f1.png", dpi=150); plt.close(fig)

    bk = check_criteria(summary)
    (C.RESULTS_DIR / "rapor.md").write_text(
        "# Sonuclar (5 kat, ortalama ± std, %)\n\n" + table + "\n\n# Basari kriterleri\n\n" + bk + "\n",
        encoding="utf-8")
    print("\n" + table + "\n\n" + bk)


def check_criteria(summary):
    clean = summary[summary.condition == "temiz"]
    if clean.empty:
        return "(temiz sonuc yok)"
    best = clean.sort_values("macro_f1_mean", ascending=False).iloc[0]
    m = best.model
    get = lambda cond, col: summary[(summary.model == m) & (summary.condition == cond)][col].squeeze()
    rows = [
        ("BK-1", "Temiz dogruluk >= %90", best.accuracy_mean >= 0.90, best.accuracy_mean),
        ("BK-2", "Makro F1 >= %85", best.macro_f1_mean >= 0.85, best.macro_f1_mean),
        ("BK-3", "Her tehlike sinifinda duyarlilik >= %90",
         all(best[f"recall_{c}_mean"] >= 0.90 for c in C.DANGER_CLASSES),
         min(best[f"recall_{c}_mean"] for c in C.DANGER_CLASSES)),
        ("BK-4", "Her tehlike sinifinda kesinlik >= %85",
         all(best[f"precision_{c}_mean"] >= 0.85 for c in C.DANGER_CLASSES),
         min(best[f"precision_{c}_mean"] for c in C.DANGER_CLASSES)),
        ("BK-5", "Normal->tehlike orani <= %5", best.normal_false_alarm_mean <= 0.05, best.normal_false_alarm_mean),
        ("BK-13", "Makro F1 std <= 3 puan", best.macro_f1_std <= 0.03, best.macro_f1_std),
    ]
    f10 = get("10dB", "macro_f1_mean")
    if np.size(f10) == 1 and not pd.isna(f10):
        rows.append(("BK-6", "10 dB makro F1 kaybi <= 10 puan", best.macro_f1_mean - f10 <= 0.10, best.macro_f1_mean - f10))
        r10 = min(float(get("10dB", f"recall_{c}_mean")) for c in C.DANGER_CLASSES)
        rows.append(("BK-7", "10 dB tehlike duyarliligi >= %80", r10 >= 0.80, r10))
    n_cond = summary.groupby("model")["condition"].nunique()
    rows.append(("BK-8", "2 model x 3 kosul", len(n_cond) == 2 and (n_cond == 3).all(), int(n_cond.sum())))
    out = [f"En iyi model (temiz makro F1): **{m.upper()}**\n", "| No | Kriter | Deger | Durum |", "|---|---|---|---|"]
    for no, desc, ok, val in rows:
        v = f"{100 * val:.1f}" if isinstance(val, float) else str(val)
        out.append(f"| {no} | {desc} | {v} | {'GECTI' if ok else 'KALDI'} |")
    return "\n".join(out)


if __name__ == "__main__":
    main()
