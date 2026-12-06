"""İP-2 çıktıları: veri setinin özeti, ön işleme ve öznitelik doğrulaması, rapor için tablo ve şekiller.

Önce `python -m src.data_manager` çalıştırılmış olmalı. Temiz öznitelikler (MFCC + Log-Mel)
yoksa burada çıkarılır ve data/features/ altına kaydedilir (model eğitimi aynı önbelleği kullanır).

  python scripts/veri_analizi.py                 # -> results/veri_analizi/
  python scripts/veri_analizi.py --no-audio-info # ham dosya bilgisi (süre, örnekleme hızı) atlanır
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as C  # noqa: E402
from src.data_manager import check_no_leakage, load_meta  # noqa: E402

CLASS_TR = {"silah": "Silah sesi", "cam": "Cam kırılması", "ciglik": "Çığlık", "normal": "Normal"}
SOURCE_TR = {"esc50": "ESC-50", "us8k": "UrbanSound8K", "fsd50k": "FSD50K", "custom": "MIVIA/özel"}


# --------------------------------------------------------------------------- yardımcılar
def md_table(df: pd.DataFrame, index=True, floatfmt="{:.2f}") -> str:
    d = df.reset_index() if index else df
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def ordered(df):
    """Satırları config'teki sınıf sırasına koyar (Toplam en sonda)."""
    order = [CLASS_TR[c] for c in C.CLASSES if CLASS_TR[c] in df.index]
    return df.loc[order + [i for i in df.index if i not in order]]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print("  sekil:", name)


# --------------------------------------------------------------------------- tablolar
def dataset_tables(meta):
    t = {}
    t["Tablo A - Sınıf x kaynak (klip sayısı)"] = ordered(pd.crosstab(
        meta.label.map(CLASS_TR), meta.source.map(SOURCE_TR), margins=True, margins_name="Toplam"))
    t["Tablo B - Sınıf x kat (5 kat, kayıt bazlı gruplu)"] = ordered(pd.crosstab(
        meta.label.map(CLASS_TR), meta.fold, margins=True, margins_name="Toplam"))
    g = meta.groupby("label").agg(klip=("path", "size"), kaynak_kayit=("group", "nunique"))
    g["kayit_basina_en_fazla_klip"] = meta.groupby(["label", "group"]).size().groupby("label").max()
    g.index = g.index.map(CLASS_TR)
    g = ordered(g)
    t["Tablo C - Kaynak kayıt (grup) istatistiği"] = g
    if "subclass" in meta:
        n = meta[meta.label == "normal"].groupby(["source", "subclass"]).size().rename("klip").reset_index()
        n["source"] = n["source"].map(SOURCE_TR)
        t["Tablo D - Normal sınıfın alt türleri"] = n.set_index(["source", "subclass"])
    return t


def audio_info(meta):
    import soundfile as sf

    rows = []
    t0 = time.time()
    for i, p in enumerate(meta.path):
        try:
            inf = sf.info(p)
            rows.append((inf.samplerate, inf.channels, inf.duration))
        except Exception:
            rows.append((np.nan, np.nan, np.nan))
        if (i + 1) % 1000 == 0:
            print(f"  dosya bilgisi {i + 1}/{len(meta)} ({time.time() - t0:.0f} sn)")
    info = meta[["label", "source"]].copy()
    info[["sr", "kanal", "sure"]] = rows
    return info


def audio_tables(info):
    t = {}
    s = info.groupby("source").agg(
        klip=("sure", "size"),
        ornekleme_hizlari=("sr", lambda x: ", ".join(f"{int(v)}" for v in sorted(x.dropna().unique()))),
        stereo_orani=("kanal", lambda x: (x > 1).mean()),
        sure_ort=("sure", "mean"), sure_min=("sure", "min"), sure_max=("sure", "max"))
    s.index = s.index.map(SOURCE_TR)
    t["Tablo E - Ham kayıt özellikleri (kaynak bazında, süre sn)"] = s
    n = C.CLIP_SECONDS
    c = info.groupby("label").agg(
        sure_ort=("sure", "mean"), sure_medyan=("sure", "median"),
        kirpilan_orani=("sure", lambda x: (x > n + 1e-3).mean()),
        doldurulan_orani=("sure", lambda x: (x < n - 1e-3).mean()))
    c.index = c.index.map(CLASS_TR)
    c = ordered(c)
    t[f"Tablo F - Süre dağılımı ve {n:g} sn'ye getirme (sınıf bazında)"] = c
    bad = info.sr.isna().sum()
    if bad:
        print(f"UYARI: {bad} dosya okunamadi")
    return t


def fig_durations(info, out):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.logspace(np.log10(0.1), np.log10(31), 40)
    for cls in C.CLASSES:
        d = info.loc[info.label == cls, "sure"].dropna()
        ax.hist(d, bins=bins, histtype="step", linewidth=1.6, label=f"{CLASS_TR[cls]} (n={len(d)})")
    ax.axvline(C.CLIP_SECONDS, color="k", linestyle="--", linewidth=1)
    ax.text(C.CLIP_SECONDS * 1.05, ax.get_ylim()[1] * 0.9, f"{C.CLIP_SECONDS:g} sn", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Ham kayıt süresi (sn, log ölçek)"); ax.set_ylabel("Klip sayısı")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    save(fig, out, "sekil_sure_dagilimi.png")


# --------------------------------------------------------------------------- şekiller
def fig_class_examples(meta, out, rng):
    import librosa

    from src.features import logmel
    from src.preprocess import preprocess

    fig, axes = plt.subplots(len(C.CLASSES), 3, figsize=(11, 2.3 * len(C.CLASSES)))
    t = np.arange(C.CLIP_SAMPLES) / C.SR
    for r, cls in enumerate(C.CLASSES):
        row = meta[meta.label == cls].sample(1, random_state=rng).iloc[0]
        y = preprocess(row.path)
        L = logmel(y)
        M = librosa.feature.mfcc(y=y, sr=C.SR, n_mfcc=C.N_MFCC, n_fft=C.N_FFT, hop_length=C.HOP,
                                 n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
        M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-8)  # yalnızca gösterim için
        axes[r, 0].plot(t, y, linewidth=0.5)
        axes[r, 0].set_ylim(-1.05, 1.05)
        axes[r, 0].set_ylabel(f"{CLASS_TR[cls]}\n({SOURCE_TR[row.source]})", fontsize=8)
        axes[r, 1].imshow(L, origin="lower", aspect="auto", cmap="magma",
                          extent=[0, C.CLIP_SECONDS, 0, C.N_MELS])
        axes[r, 2].imshow(M, origin="lower", aspect="auto", cmap="coolwarm",
                          extent=[0, C.CLIP_SECONDS, 0, C.N_MFCC])
        if r == 0:
            axes[r, 0].set_title("Dalga biçimi (ön işleme sonrası)", fontsize=9)
            axes[r, 1].set_title(f"Log-Mel ({C.N_MELS} bant) — CNN girişi", fontsize=9)
            axes[r, 2].set_title(f"MFCC ({C.N_MFCC} katsayı, katsayı bazında normalize) — SVM girişi", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Zaman (sn)")
    save(fig, out, "sekil_sinif_ornekleri.png")


def fig_preprocessing(meta, out):
    """Uzun bir kayıttan en yüksek enerjili 2 sn'lik pencerenin seçilmesi."""
    from src.preprocess import fix_length, load_audio, peak_normalize

    long_rows = meta[(meta.source == "fsd50k") & (meta.label != "normal")]
    if long_rows.empty:
        long_rows = meta
    best = None
    for p in long_rows.path.head(60):      # ilk 60 adaydan en uzununu seç (hızlı)
        y = load_audio(p)
        if best is None or len(y) > len(best[1]):
            best = (p, y)
    p, y = best
    y = peak_normalize(y)
    win = fix_length(y)
    start = next(i for i in range(0, len(y) - len(win) + 1, C.HOP) if np.array_equal(y[i:i + len(win)], win))
    t = np.arange(len(y)) / C.SR
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(t, y, linewidth=0.4, color="0.4")
    ax.axvspan(start / C.SR, (start + len(win)) / C.SR, color="tab:orange", alpha=0.3,
               label=f"Seçilen {C.CLIP_SECONDS:g} sn (en yüksek enerji)")
    ax.set_xlabel("Zaman (sn)"); ax.set_ylabel("Genlik"); ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Ön işleme: {len(y) / C.SR:.1f} sn'lik kayıttan pencere seçimi ({Path(p).name})", fontsize=9)
    save(fig, out, "sekil_on_isleme_pencere.png")


def fig_noise(meta, out, rng):
    """FG-5: aynı klibin temiz / 20 dB / 10 dB hâlleri ve ölçülen SNR."""
    from src.features import logmel
    from src.noise import measured_snr, mix_at_snr
    from src.preprocess import load_audio, preprocess

    pool_p = C.META_DIR / "noise_pool.csv"
    pool = pd.read_csv(pool_p)["path"].tolist() if pool_p.exists() else []
    if not pool:
        print("  gurultu havuzu bos, gurultu sekli atlandi")
        return None
    row = meta[meta.label == "silah"].sample(1, random_state=rng).iloc[0]
    y = preprocess(row.path)
    noise = load_audio(pool[rng.integers(len(pool))])
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
    results = []
    for ax, snr in zip(axes, [None, 20, 10]):
        if snr is None:
            z, title = y, "Temiz"
        else:
            z, sp, npart = mix_at_snr(y, noise, snr, np.random.default_rng(C.SEED), return_parts=True)
            m = measured_snr(sp, npart)
            results.append((snr, m))
            title = f"Hedef {snr} dB (ölçülen {m:.2f} dB)"
        ax.imshow(logmel(z), origin="lower", aspect="auto", cmap="magma", extent=[0, C.CLIP_SECONDS, 0, C.N_MELS])
        ax.set_title(title, fontsize=9); ax.set_xlabel("Zaman (sn)")
    axes[0].set_ylabel("Mel bandı")
    fig.suptitle(f"Gürültü ekleme örneği — silah sesi ({SOURCE_TR[row.source]})", fontsize=10)
    save(fig, out, "sekil_gurultu_snr.png")
    return results


def fig_pca(M, meta, out):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    Z = PCA(n_components=2, random_state=C.SEED)
    P = Z.fit_transform(StandardScaler().fit_transform(M))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for cls in C.CLASSES:
        k = (meta.label == cls).to_numpy()
        ax.scatter(P[k, 0], P[k, 1], s=4, alpha=0.5, label=CLASS_TR[cls])
    ev = Z.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 (%{ev[0]:.1f})"); ax.set_ylabel(f"PC2 (%{ev[1]:.1f})")
    ax.set_title("MFCC öznitelik vektörlerinin PCA ile 2B gösterimi", fontsize=9)
    ax.legend(markerscale=3, fontsize=8); ax.grid(alpha=0.3)
    save(fig, out, "sekil_mfcc_pca.png")


# --------------------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "veri_analizi"))
    ap.add_argument("--no-audio-info", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    meta = load_meta()
    check_no_leakage(meta)
    print(f"metadata: {len(meta)} klip, {meta.group.nunique()} kaynak kayit, sizinti kontrolu GECTI")

    tables = dataset_tables(meta)
    info = None
    if not a.no_audio_info:
        print("Ham dosya bilgileri okunuyor...")
        info = audio_info(meta)
        tables.update(audio_tables(info))
        info.to_csv(out / "ham_dosya_bilgisi.csv", index=False)
        fig_durations(info, out)

    print("Temiz oznitelikler (MFCC + Log-Mel)...")
    from src.features import LOGMEL_SHAPE, MFCC_DIM, build_cache

    t0 = time.time()
    M, L = build_cache(meta, "clean")
    ok = bool(np.isfinite(M).all() and np.isfinite(L).all())
    feat = pd.DataFrame({
        "oznitelik": ["MFCC istatistik vektörü (SVM)", "Log-Mel spektrogram (CNN)"],
        "boyut": [f"{len(M)} x {MFCC_DIM}", f"{len(L)} x {LOGMEL_SHAPE[0]} x {LOGMEL_SHAPE[1]}"],
        "dosya": [f"data/features/clean_mfcc.npy ({M.nbytes / 1e6:.0f} MB)",
                  f"data/features/clean_logmel.npy ({L.nbytes / 1e6:.0f} MB)"],
        "sonlu_deger": ["evet" if np.isfinite(M).all() else "HAYIR", "evet" if np.isfinite(L).all() else "HAYIR"],
    })
    tables["Tablo G - Çıkarılan öznitelikler"] = feat
    print(f"  {time.time() - t0:.0f} sn, tum degerler sonlu: {ok}")

    print("Sekiller...")
    fig_class_examples(meta, out, rng)
    fig_preprocessing(meta, out)
    snr = fig_noise(meta, out, rng)
    fig_pca(M, meta, out)

    lines = ["# İP-2 Veri Hazırlama Çıktıları\n",
             f"- Toplam klip: **{len(meta)}**, kaynak kayıt (grup): **{meta.group.nunique()}**",
             "- Kayıt bazlı bölme: aynı kaynak kayıttan gelen klipler tek bir katta (sızıntı kontrolü geçti)",
             f"- Ön işleme: {C.SR} Hz, mono, tepe normalizasyonu, {C.CLIP_SECONDS:g} sn "
             f"(uzun kayıtta en yüksek enerjili pencere, kısa kayıtta sessizlikle doldurma)"]
    if snr:
        lines.append("- Gürültü modülü doğrulaması (FG-5): " +
                     ", ".join(f"hedef {s} dB → ölçülen {m:.2f} dB" for s, m in snr))
    lines.append("")
    for name, df in tables.items():
        df = df.rename_axis(index=lambda n: {"label": "Sınıf", "source": "Kaynak", "subclass": "Alt tür"}.get(n, n))
        lines += [f"## {name}\n", md_table(df, index=not isinstance(df.index, pd.RangeIndex)), ""]
        safe = name.split(" - ")[0].replace(" ", "_").lower()
        df.to_csv(out / f"{safe}.csv")
    lines += ["## Şekiller\n"] + [f"- `{p.name}`" for p in sorted(out.glob("*.png"))]
    (out / "veri_ozeti.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nTamamlandi -> {out}/veri_ozeti.md")


if __name__ == "__main__":
    main()
