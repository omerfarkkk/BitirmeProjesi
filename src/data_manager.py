"""Veri Yönetimi Modülü.
Farklı veri setlerini okur, etiketleri 4 ortak sınıfa eşler, kayıt bazında gruplayıp
sınıf dengeli 5 kata böler ve sonucu data/meta/metadata.csv'ye yazar.
Tüm deneyler bu tek CSV'yi kullanır -> herkes aynı bölmeyle çalışır (FOG-2, FOG-3).

Beklenen klasör yapısı (bulunamayan veri seti sessizce atlanır):
  data/raw/ESC-50/            meta/esc50.csv, audio/*.wav
  data/raw/UrbanSound8K/      metadata/UrbanSound8K.csv, audio/fold*/...
  data/raw/FSD50K/            FSD50K.ground_truth/{dev,eval}.csv, FSD50K.{dev,eval}_audio/*.wav
  data/raw/custom/<sinif>/    <grup>__<herhangi>.wav  (MIVIA, kendi kayıtlarınız vb.)
  data/raw/noise/             *.wav  (ek gürültü dosyaları)

Çalıştırma:  python -m src.data_manager
"""
import argparse
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def load_esc50(root):
    meta = root / "meta" / "esc50.csv"
    if not meta.exists():
        return pd.DataFrame(), pd.DataFrame()
    df = pd.read_csv(meta)
    df["path"] = df["filename"].map(lambda f: str(root / "audio" / f))
    # Aynı Freesound kaydından kesilmiş parçalar aynı 'src_file'ı taşır -> grup.
    df["group"] = "fs_" + df["src_file"].astype(str)
    data = df[df["category"].isin(C.ESC50_MAP)].assign(
        label=lambda d: d["category"].map(C.ESC50_MAP), source="esc50",
        orig_label=lambda d: d["category"])
    noise = df[df["category"].isin(C.NOISE_ESC50)].assign(source="esc50")
    return data, noise


def load_us8k(root):
    meta = root / "metadata" / "UrbanSound8K.csv"
    if not meta.exists():
        return pd.DataFrame(), pd.DataFrame()
    df = pd.read_csv(meta)
    df["path"] = [str(root / "audio" / f"fold{f}" / n) for f, n in zip(df["fold"], df["slice_file_name"])]
    df["group"] = "fs_" + df["fsID"].astype(str)
    data = df[df["class"].isin(C.US8K_MAP)].assign(
        label=lambda d: d["class"].map(C.US8K_MAP), source="us8k", orig_label=lambda d: d["class"])
    noise = df[df["class"].isin(C.NOISE_US8K)].assign(source="us8k")
    return data, noise


def load_fsd50k(root):
    rows = []
    for split in ["dev", "eval"]:
        gt = root / "FSD50K.ground_truth" / f"{split}.csv"
        if not gt.exists():
            continue
        df = pd.read_csv(gt)
        for fname, labels in zip(df["fname"], df["labels"]):
            labs = set(str(labels).split(","))
            for fsd_label, ours in C.FSD50K_MAP:
                if fsd_label in labs:
                    rows.append(dict(path=str(root / f"FSD50K.{split}_audio" / f"{fname}.wav"),
                                     group=f"fs_{fname}", label=ours, source="fsd50k",
                                     orig_label=fsd_label))
                    break
    return pd.DataFrame(rows), pd.DataFrame()


def load_custom(root):
    rows = []
    for cls in C.CLASSES:
        for p in sorted((root / cls).glob("*.wav")) if (root / cls).exists() else []:
            group = p.stem.split("__")[0]       # MIVIA: aynı olayın farklı SNR sürümleri aynı grup
            rows.append(dict(path=str(p), group=f"custom_{group}", label=cls,
                             source="custom", orig_label=cls))
    return pd.DataFrame(rows), pd.DataFrame()


def build(seed: int = C.SEED) -> pd.DataFrame:
    parts, noises = [], []
    for loader, sub in [(load_esc50, "ESC-50"), (load_us8k, "UrbanSound8K"),
                        (load_fsd50k, "FSD50K"), (load_custom, "custom")]:
        d, n = loader(C.RAW_DIR / sub)
        print(f"{sub:13s}: {len(d):5d} kayit, {len(n):4d} gurultu dosyasi")
        parts.append(d)
        noises.append(n)
    cols = ["path", "group", "label", "source", "orig_label"]
    meta = pd.concat([p[cols] for p in parts if len(p)], ignore_index=True)
    if meta.empty:
        raise SystemExit("Hic veri bulunamadi. data/raw altina veri setlerini koyun (README).")

    # Aynı Freesound kaydı birden fazla veri setinde olabilir (ESC-50, US8K, FSD50K hepsi Freesound'dan).
    # Aynı path'i tekrar sayma; aynı grubu farklı sınıflara koyan çakışmaları at.
    meta = meta.drop_duplicates("path")
    conflict = meta.groupby("group")["label"].nunique()
    bad = conflict[conflict > 1].index
    if len(bad):
        print(f"UYARI: {len(bad)} grup birden fazla sinifta -> cikarildi")
        meta = meta[~meta["group"].isin(bad)]

    # Normal sınıfı sınırla (R2)
    danger_max = meta[meta.label != "normal"].label.value_counts().max()
    cap = int(danger_max * C.MAX_NORMAL_RATIO) if pd.notna(danger_max) else None
    normal = meta[meta.label == "normal"]
    if cap and len(normal) > cap:
        normal = normal.sample(cap, random_state=seed)
        meta = pd.concat([meta[meta.label != "normal"], normal])
    meta = meta.sort_values(["label", "group", "path"]).reset_index(drop=True)

    # Kayıt bazında gruplanmış, sınıf dengeli 5 kat (R3: veri sızıntısını önler)
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=seed)
    meta["fold"] = -1
    for k, (_, test_idx) in enumerate(sgkf.split(meta, meta["label"], meta["group"])):
        meta.loc[test_idx, "fold"] = k

    # Gürültü havuzu: veri setlerinden ayrılan kategoriler + data/raw/noise
    noise = pd.concat([n[["path"]] for n in noises if len(n)], ignore_index=True) \
        if any(len(n) for n in noises) else pd.DataFrame(columns=["path"])
    extra = sorted(C.NOISE_DIR.glob("*.wav")) if C.NOISE_DIR.exists() else []
    noise = pd.concat([noise, pd.DataFrame({"path": [str(p) for p in extra]})], ignore_index=True)

    C.META_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(C.META_DIR / "metadata.csv", index=False)
    noise.to_csv(C.META_DIR / "noise_pool.csv", index=False)
    report(meta)
    print(f"Gurultu havuzu: {len(noise)} dosya")
    return meta


def check_no_leakage(meta: pd.DataFrame):
    """Her grup tek bir katta olmalı."""
    n = meta.groupby("group")["fold"].nunique()
    assert (n == 1).all(), f"SIZINTI: {list(n[n > 1].index[:5])}"


def report(meta: pd.DataFrame):
    check_no_leakage(meta)
    print("\nSinif x kat dagilimi:")
    print(pd.crosstab(meta["label"], meta["fold"], margins=True))
    print("\nSinif x kaynak:")
    print(pd.crosstab(meta["label"], meta["source"], margins=True))


def load_meta() -> pd.DataFrame:
    return pd.read_csv(C.META_DIR / "metadata.csv")


def split_indices(meta: pd.DataFrame, k: int):
    """Tur k: test=k, doğrulama=(k+1)%5, eğitim=kalan 3 kat (~%60/%20/%20)."""
    val = (k + 1) % C.N_FOLDS
    tr = meta.index[~meta.fold.isin([k, val])].to_numpy()
    va = meta.index[meta.fold == val].to_numpy()
    te = meta.index[meta.fold == k].to_numpy()
    return tr, va, te


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEED)
    build(ap.parse_args().seed)
