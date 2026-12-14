# İP-2 Veri Hazırlama Çıktıları

- Toplam klip: **3232**, kaynak kayıt (grup): **2658**
- Kayıt bazlı bölme: aynı kaynak kayıttan gelen klipler tek bir katta (sızıntı kontrolü geçti)
- Ön işleme: 16000 Hz, mono, tepe normalizasyonu, 2 sn (uzun kayıtta en yüksek enerjili pencere, kısa kayıtta sessizlikle doldurma)
- Gürültü modülü doğrulaması (FG-5): hedef 20 dB → ölçülen 20.00 dB, hedef 10 dB → ölçülen 10.00 dB

## Tablo A - Sınıf x kaynak (klip sayısı)

| Sınıf | ESC-50 | FSD50K | UrbanSound8K | Toplam |
|---|---|---|---|---|
| Silah sesi | 0 | 479 | 374 | 853 |
| Cam kırılması | 39 | 508 | 0 | 547 |
| Çığlık | 0 | 373 | 0 | 373 |
| Normal | 599 | 500 | 360 | 1459 |
| Toplam | 638 | 1860 | 734 | 3232 |

## Tablo B - Sınıf x kat (5 kat, kayıt bazlı gruplu)

| Sınıf | 0 | 1 | 2 | 3 | 4 | Toplam |
|---|---|---|---|---|---|---|
| Silah sesi | 153 | 171 | 192 | 194 | 143 | 853 |
| Cam kırılması | 99 | 113 | 106 | 107 | 122 | 547 |
| Çığlık | 85 | 73 | 76 | 72 | 67 | 373 |
| Normal | 323 | 274 | 292 | 295 | 275 | 1459 |
| Toplam | 660 | 631 | 666 | 668 | 607 | 3232 |

## Tablo C - Kaynak kayıt (grup) istatistiği

| Sınıf | klip | kaynak_kayit | kayit_basina_en_fazla_klip |
|---|---|---|---|
| Silah sesi | 853 | 543 | 25 |
| Cam kırılması | 547 | 510 | 4 |
| Çığlık | 373 | 373 | 1 |
| Normal | 1459 | 1232 | 8 |

## Tablo D - Normal sınıfın alt türleri

| Kaynak | Alt tür | klip |
|---|---|---|
| ESC-50 | can_opening | 40 |
| ESC-50 | car_horn | 40 |
| ESC-50 | church_bells | 40 |
| ESC-50 | clapping | 39 |
| ESC-50 | clock_alarm | 40 |
| ESC-50 | coughing | 40 |
| ESC-50 | crying_baby | 40 |
| ESC-50 | dog | 40 |
| ESC-50 | door_wood_creaks | 40 |
| ESC-50 | door_wood_knock | 40 |
| ESC-50 | fireworks | 40 |
| ESC-50 | footsteps | 40 |
| ESC-50 | keyboard_typing | 40 |
| ESC-50 | laughing | 40 |
| ESC-50 | siren | 40 |
| FSD50K | Applause | 63 |
| FSD50K | Crushing | 64 |
| FSD50K | Door | 54 |
| FSD50K | Fireworks | 64 |
| FSD50K | Knock | 64 |
| FSD50K | Laughter | 64 |
| FSD50K | Slam | 64 |
| FSD50K | Thump_and_thud | 63 |
| UrbanSound8K | car_horn | 51 |
| UrbanSound8K | children_playing | 51 |
| UrbanSound8K | dog_bark | 51 |
| UrbanSound8K | drilling | 52 |
| UrbanSound8K | jackhammer | 52 |
| UrbanSound8K | siren | 51 |
| UrbanSound8K | street_music | 52 |

## Tablo E - Ham kayıt özellikleri (kaynak bazında, süre sn)

| Kaynak | klip | ornekleme_hizlari | stereo_orani | sure_ort | sure_min | sure_max |
|---|---|---|---|---|---|---|
| ESC-50 | 638 | 44100 | 0.00 | 5.00 | 5.00 | 5.00 |
| FSD50K | 1860 | 44100 | 0.00 | 4.95 | 0.30 | 101.81 |
| UrbanSound8K | 734 | 8000, 11025, 16000, 22050, 24000, 44100, 48000, 96000, 192000 | 0.94 | 2.57 | 0.17 | 4.00 |

## Tablo F - Süre dağılımı ve 2 sn'ye getirme (sınıf bazında)

| Sınıf | sure_ort | sure_medyan | kirpilan_orani | doldurulan_orani |
|---|---|---|---|---|
| Silah sesi | 3.30 | 1.87 | 0.45 | 0.54 |
| Cam kırılması | 4.19 | 2.71 | 0.61 | 0.39 |
| Çığlık | 4.39 | 2.72 | 0.62 | 0.37 |
| Normal | 5.17 | 5.00 | 0.86 | 0.14 |

## Tablo G - Çıkarılan öznitelikler

| oznitelik | boyut | dosya | sonlu_deger |
|---|---|---|---|
| MFCC istatistik vektörü (SVM) | 3232 x 160 | data/features/clean_mfcc.npy (2 MB) | evet |
| Log-Mel spektrogram (CNN) | 3232 x 64 x 101 | data/features/clean_logmel.npy (84 MB) | evet |

## Şekiller

- `sekil_gurultu_snr.png`
- `sekil_mfcc_pca.png`
- `sekil_on_isleme_pencere.png`
- `sekil_sinif_ornekleri.png`
- `sekil_sure_dagilimi.png`
