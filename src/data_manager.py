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
from pathlib import Path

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
        orig_label=lambda d: d["category"], subclass=lambda d: d["category"])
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
        label=lambda d: d["class"].map(C.US8K_MAP), source="us8k", orig_label=lambda d: d["class"],
        subclass=lambda d: d["class"])
    noise = df[df["class"].isin(C.NOISE_US8K)].assign(source="us8k")
    return data, noise


def fsd50k_label(labels):
    """FSD50K etiket kümesi -> (sınıf, alt tür) ya da (None, None).

    - Tam olarak bir tehlike sınıfına eşleniyorsa o sınıf.
    - Birden fazla farklı tehlike sınıfına eşleniyorsa belirsiz -> atlanır.
    - Tehlike yoksa: FSD50K_EXCLUDE'dan etiket varsa atlanır, FSD50K_NORMAL'dan varsa normal.
    """
    danger = {ours for fsd_label, ours in C.FSD50K_MAP if fsd_label in labels}
    if len(danger) == 1:
        cls = danger.pop()
        return cls, cls
    if len(danger) > 1 or labels & set(C.FSD50K_EXCLUDE):
        return None, None
    for n in C.FSD50K_NORMAL:
        if n in labels:
            return "normal", n
    return None, None


def load_fsd50k(root):
    rows, missing = [], {"tehlike": 0, "normal": 0}
    for split in ["dev", "eval"]:
        gt = root / "FSD50K.ground_truth" / f"{split}.csv"
        if not gt.exists():
            continue
        df = pd.read_csv(gt)
        for fname, labels in zip(df["fname"], df["labels"]):
            labs = set(str(labels).split(","))
            label, sub = fsd50k_label(labs)
            if label is None:
                continue
            path = root / f"FSD50K.{split}_audio" / f"{fname}.wav"
            if not path.exists():  # yalnızca seçilen klipler indirildi
                missing["normal" if label == "normal" else "tehlike"] += 1
                continue
            rows.append(dict(path=str(path), group=f"fs_{fname}", label=label, source="fsd50k",
                             orig_label=str(labels), subclass=sub))
    if missing["tehlike"]:
        print(f"UYARI: FSD50K'da diskte bulunmayan {missing['tehlike']} tehlike klibi atlandi")
    if missing["normal"]:
        print(f"FSD50K: indirilmemis {missing['normal']} uygun normal klip atlandi (beklenen)")
    return pd.DataFrame(rows), pd.DataFrame()


def load_custom(root):
    rows = []
    for cls in C.CLASSES:
        for p in sorted((root / cls).glob("*.wav")) if (root / cls).exists() else []:
            group = p.stem.split("__")[0]       # MIVIA: aynı olayın farklı SNR sürümleri aynı grup
            rows.append(dict(path=str(p), group=f"custom_{group}", label=cls,
                             source="custom", orig_label=cls, subclass=cls))
    return pd.DataFrame(rows), pd.DataFrame()


def build(seed: int = C.SEED) -> pd.DataFrame:
    parts, noises = [], []  # noises: veri setlerinden gürültüye ayrılan kategoriler
    for loader, sub in [(load_esc50, "ESC-50"), (load_us8k, "UrbanSound8K"),
                        (load_fsd50k, "FSD50K"), (load_custom, "custom")]:
        d, n = loader(C.RAW_DIR / sub)
        print(f"{sub:13s}: {len(d):5d} kayit, {len(n):4d} gurultu dosyasi")
        parts.append(d)
        noises.append(n)
    cols = ["path", "group", "label", "source", "orig_label", "subclass"]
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

    # Normal sınıfı kaynak ve alt tür bazında sınırla (R2, R4)
    meta = cap_normal(meta, C.NORMAL_CAP, seed)
    meta = meta.sort_values(["label", "group", "path"]).reset_index(drop=True)

    # Kayıt bazında gruplanmış, sınıf dengeli 5 kat (R3: veri sızıntısını önler)
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=seed)
    meta["fold"] = -1
    for k, (_, test_idx) in enumerate(sgkf.split(meta, meta["label"], meta["group"])):
        meta.loc[test_idx, "fold"] = k

    C.META_DIR.mkdir(parents=True, exist_ok=True)
    # Yollar RAW_DIR'e göre GÖRELİ kaydedilir: metadata.csv git'e eklenir ve herkesin
    # bilgisayarında / Colab'da aynen çalışır. load_meta() tam yola çevirir.
    meta.assign(path=meta["path"].map(_to_rel)).to_csv(C.META_DIR / "metadata.csv", index=False)
    noise = save_noise_pool(noises)
    report(meta)
    print(f"Gurultu havuzu: {len(noise)} dosya")
    return meta


def save_noise_pool(noises=None) -> pd.DataFrame:
    """Gürültü havuzu = veri setlerinden ayrılan kategoriler (NOISE_ESC50, NOISE_US8K) + data/raw/noise/*.wav.
    metadata.csv gibi yollar data/raw'a göre GÖRELİ ve SIRALI kaydedilir: gürültü ataması listedeki
    sıraya bağlı olduğundan Mac'te ve Colab'da aynı kayda aynı gürültü eklenir."""
    if noises is None:
        noises = [load_esc50(C.RAW_DIR / "ESC-50")[1], load_us8k(C.RAW_DIR / "UrbanSound8K")[1]]
    paths = [p for n in noises if len(n) for p in n["path"]]
    if C.NOISE_DIR.exists():
        paths += [str(p) for p in C.NOISE_DIR.glob("*.wav")]
    noise = pd.DataFrame({"path": sorted({_to_rel(p) for p in paths})})
    C.META_DIR.mkdir(parents=True, exist_ok=True)
    noise.to_csv(C.META_DIR / "noise_pool.csv", index=False)
    return noise


def load_noise_pool() -> list:
    """Gürültü dosyalarının tam yolları. noise_pool.csv yoksa (ör. data_manager adımı atlandıysa)
    veri setlerinden yeniden oluşturulur."""
    p = C.META_DIR / "noise_pool.csv"
    if not p.exists():
        print("noise_pool.csv yok, veri setlerinden olusturuluyor...")
        save_noise_pool()
    paths = pd.read_csv(p)["path"].dropna().tolist()
    return [x if Path(x).is_absolute() else str(C.RAW_DIR / x) for x in paths]


def _equal_quota(sizes: dict, total: int) -> dict:
    """total'ı alt türlere olabildiğince eşit böler; küçük alt türden artan pay diğerlerine geçer."""
    quota, left = {}, total
    keys = sorted(sizes, key=lambda k: (sizes[k], k))
    for i, k in enumerate(keys):
        quota[k] = min(sizes[k], left // (len(keys) - i))
        left -= quota[k]
    return quota


def cap_normal(meta: pd.DataFrame, caps: dict, seed: int = C.SEED) -> pd.DataFrame:
    """Her kaynaktaki normal klip sayısını caps[kaynak] ile sınırlar; sınır o kaynağın
    alt türleri (subclass) arasında eşit dağıtılır. caps'te olmayan / None olan kaynak aynen kalır."""
    keep = [meta[meta.label != "normal"]]
    for src, part in meta[meta.label == "normal"].groupby("source"):
        cap = caps.get(src)
        if not cap or len(part) <= cap:
            keep.append(part)
            continue
        quota = _equal_quota(part.groupby("subclass").size().to_dict(), cap)
        for sub, g in part.groupby("subclass"):
            keep.append(g.sample(quota[sub], random_state=seed))
    return pd.concat(keep)


def _to_rel(path) -> str:
    p = Path(path)
    try:
        return p.relative_to(C.RAW_DIR).as_posix()
    except ValueError:
        return str(p)            # RAW_DIR dışındaysa olduğu gibi


def clip_durations(meta: pd.DataFrame) -> "pd.Series":
    """Ham kayıt süreleri (sn), meta satır sırasıyla. Yalnızca dosya başlığı okunur; sonuç
    data/meta/sureler.csv'de (göreli yolla) önbelleğe alınır. Dolgulu/dolgusuz ayrımı için kullanılır."""
    import soundfile as sf
    cache = C.META_DIR / "sureler.csv"
    rel = meta["path"].map(_to_rel)
    known = {}
    if cache.exists():
        known = dict(pd.read_csv(cache).itertuples(index=False, name=None))
    missing = [i for i, r in enumerate(rel) if r not in known]
    for i in missing:
        info = sf.info(meta["path"].iloc[i])
        known[rel.iloc[i]] = info.frames / info.samplerate
    if missing:
        C.META_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(sorted(known.items()), columns=["path", "sure"]).to_csv(cache, index=False)
    return pd.Series([known[r] for r in rel], index=meta.index, name="sure")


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
    if "subclass" in meta:
        normal = meta[meta.label == "normal"]
        print("\nNormal sinif alt turleri (kaynak / tur / klip):")
        print(normal.groupby(["source", "subclass"]).size().to_string())


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(C.META_DIR / "metadata.csv")
    meta["path"] = [p if Path(p).is_absolute() else str(C.RAW_DIR / p) for p in meta["path"]]
    return meta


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
