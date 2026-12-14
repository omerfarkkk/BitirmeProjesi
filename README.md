# Ortam Seslerinden Tehlikeli Olay Sınıflandırma (GRUP TEHLİKE)

MFCC + SVM ile Log-Mel + CNN'in silah sesi / cam kırılması / çığlık / normal sınıflarında,
temiz, 20 dB ve 10 dB SNR koşullarında karşılaştırılması. Danışman: Dr. Öğr. Üyesi Volkan Çetin.

## Kurulum (BK-14: 1 saatte çalışmalı)

```bash
git clone <repo-url> && cd tehlike-ses
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                            # birim testler (FG-1,2,3,5,6)
```

## Klasör yapısı

```
src/
  config.py        # TÜM sabitler (sınıflar, 16 kHz, 2 sn, MFCC/Mel ayarları, etiket eşlemeleri)
  data_manager.py  # Veri Yönetimi: veri setlerini oku -> 4 sınıf -> gruplu 5 kat -> metadata.csv
  preprocess.py    # Ön İşleme: 16 kHz mono, normalize, 2 sn (en yüksek enerjili pencere)
  noise.py         # Gürültü Ekleme: hedef SNR'de karıştırma (sadece test)
  features.py      # Öznitelik: MFCC istatistik vektörü (160) + log-Mel (64x101), diske önbellek
  train_svm.py     # SVM eğitimi + doğrulama katında grid search
  cnn_model.py     # Küçük CNN (~390K parametre)
  train_cnn.py     # CNN eğitimi, erken durdurma, checkpoint (Colab kopsa da devam eder)
  evaluate.py      # 2 model x 3 koşul x 5 kat -> tablolar, karışıklık matrisleri, SNR-F1, BK kontrolü
  classify.py      # Sınıflandırma çekirdeği (prototip bunu kullanır)
app.py             # Gradio arayüzü
scripts/make_synthetic.py  # gerçek veri yokken hattı denemek için sahte veri
tests/             # pytest
data/raw/          # veri setleri (git'e EKLENMEZ)
```

## Veri setlerini yerleştirme

| Veri seti | Nereye | Ne veriyor | Not |
|---|---|---|---|
| ESC-50 | `data/raw/ESC-50/` (meta/, audio/) | cam (`glass_breaking`, 40 klip) + zor normal sesler + gürültü | GitHub'dan indirilir, CC BY-NC |
| UrbanSound8K | `data/raw/UrbanSound8K/` (metadata/, audio/fold1..10) | silah (`gun_shot`) + normal + gürültü | Zenodo, CC BY-NC |
| FSD50K | `data/raw/FSD50K/` (FSD50K.ground_truth/, FSD50K.dev_audio/, FSD50K.eval_audio/) | silah, cam (`Shatter`), çığlık (`Screaming`) + zor normal sesler | Zenodo, ~25 GB. Tamamını indirmeyin: `notebooks/01_fsd50k_indir.ipynb` Colab'da yalnızca gerekli ~3400 klibi Drive'a çıkarır |
| MIVIA Audio Events | `data/raw/custom/<sinif>/<olayID>__<snr>.wav` | silah, cam, çığlık | **Kullanılmadı:** site Türkiye'den, VPN'den ve Colab'dan erişime kapalı; e-posta ile başvuruya yanıt gelmedi (risk R1 yedek planı: FSD50K). Erişim sağlanırsa bu klasöre eklenir |

`custom/` klasöründe dosya adındaki `__` öncesi kısım **grup kimliğidir**: aynı olayın farklı
SNR sürümleri aynı ada sahip olmalı ki aynı kata düşsün (R3).

Sınıf eşlemeleri `src/config.py` içinde (`ESC50_MAP`, `US8K_MAP`, `FSD50K_MAP`, `FSD50K_NORMAL`).
Normal sınıf kaynak başına `NORMAL_CAP` ile sınırlanır ve sınır alt türler arasında eşit dağıtılır (R2, R4). Gürültü
havuzu için ayrılan kategoriler (`NOISE_ESC50`, `NOISE_US8K`) normal sınıfa **alınmaz**.

## Çalıştırma sırası

```bash
python -m src.data_manager         # metadata.csv + folds + gürültü havuzu, dağılım tablosu basar
python -m src.train_svm            # 5 tur SVM
python -m src.train_cnn            # 5 tur CNN (Colab GPU önerilir)
python -m src.evaluate             # results/rapor.md, summary.csv, cm_*.png, snr_f1.png
python -m src.train_svm --final    # prototip için nihai modeller
python -m src.train_cnn --final
python app.py                      
```

Kısa klip dolgu yöntemi (`config.PAD_MODE`: `zero` sessizlik / `repeat` tekrar) için karşılaştırma:
`python scripts/dolgu_karsilastirma.py` (Colab: `notebooks/04_dolgu_karsilastirma.ipynb`).
`PAD_MODE` değiştirilirse `data/features/clean_*` önbelleğini silip yeniden üretin.

Gerçek veri gelmeden denemek için önce `python scripts/make_synthetic.py` çalıştırın.
Gerçek veriye geçerken `data/raw/custom`, `data/raw/noise`, `data/features`, `models`, `results` klasörlerini silin.

## Colab + Drive ile çalışma

Veri setleri Drive'da `MyDrive/bitirme_veri/` altında tutulur ve ekip üyeleriyle paylaşılır.
`notebooks/02_colab_calistir.ipynb` kodu GitHub'dan çeker, Drive klasörlerini `data/raw/` altına bağlar,
öznitelik / model / sonuçları `MyDrive/bitirme_calisma/` altına yazar.

Beklenen veri dağılımı (gerçek etiket dosyalarıyla, Aralık 2026):

| sınıf | ESC-50 | UrbanSound8K | FSD50K | toplam |
|---|---|---|---|---|
| silah | – | 374 | 479 | 853 |
| cam | 39 | – | 508 | 547 |
| ciglik | – | – | 373 | 373 |
| normal | 599 | 360 | 500 | 1459 |

## Tekrarlanabilirlik (FOG-2)
Tüm tohumlar `config.SEED` ile sabit; kat atamaları `data/meta/metadata.csv`'de kayıtlı.
metadata.csv'deki yollar `data/raw/`'a göre görelidir, her bilgisayarda aynen çalışır.
`metadata.csv`'yi git'e ekleyin ki iki ekip üyesi birebir aynı bölmeyi kullansın.

Güncel bölme (13 Aralık 2026, `main` e5845d5 ile üretildi): 3232 klip, 2658 kaynak kayıt; silah 853, cam 547, çığlık 373, normal 1459. Her kaynak kayıt tek bir katta (sızıntı kontrolü geçti).
Öznitelik ayarı değişirse `data/features/` silinmeli (önbellek).
