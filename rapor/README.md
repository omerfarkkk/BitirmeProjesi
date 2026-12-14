# Güz Dönemi (Bitirme Çalışması I) Final Raporu

Bölüm metinleri, şekiller ve kaynakça bu klasörde. `main.pdf` yalnızca **önizleme**: üniversitenin
şablonu yerine basit bir ana dosyayla derlendi. Teslim edilecek rapor Overleaf'teki şablonla derlenecek.

## Klasör yapısı

```
rapor/
  bolumler/
    ozet.tex  kisaltmalar.tex  semboller.tex
    1_giris.tex  2_literatur.tex  3_materyal_yontem.tex  4_calismalar.tex  5_gelecek.tex
  sekiller/          # rapordaki tüm şekiller (PNG)
  referanslar.bib    # kaynakça
  kaynak/            # şekil ve tabloların üretildiği deney çıktıları (veri analizi, dolgu karşılaştırmaları)
  sekil_uret.py      # mimari, Gantt ve dolgu şekillerini yeniden üretir
  main.tex / main.pdf  # önizleme
```

## Overleaf şablonuna aktarma

1. `bolumler/`, `sekiller/` klasörlerini ve `referanslar.bib` dosyasını Overleaf projesine yükleyin.
   Şablonda zaten bir `referanslar.bib` varsa içeriğini bu dosyayla değiştirin.
2. Şablonun preamble'ına (paketlerin olduğu yere), yoksa şu paketleri ekleyin:
   ```latex
   \usepackage{graphicx,booktabs,tabularx,multirow,makecell,array,float,amsmath}
   ```
3. Yine preamble'a bölüm dosyalarının kullandığı iki komutu ekleyin.
   Şablonda ana bölümler (`1. GİRİŞ`) `\section` ise:
   ```latex
   \newcommand{\altbaslik}{\subsection}
   \newcommand{\altaltbaslik}{\subsubsection}
   ```
   Ana bölümler `\chapter` ise:
   ```latex
   \newcommand{\altbaslik}{\section}
   \newcommand{\altaltbaslik}{\subsection}
   ```
4. Şablondaki her bölümün açıklama metnini silip yerine ilgili dosyayı ekleyin. Başlığın kendisi kalsın:
   ```latex
   \section{GİRİŞ}            % şablondaki başlık
   \input{bolumler/1_giris}
   ```
   - 3. bölümde şablonun "3.1" ve "3.2" alt başlıkları dosyanın **içinde** var; şablondaki o iki başlığı silin.
   - Özet: `\input{bolumler/ozet}` (anahtar kelimeler dosyanın sonunda).
   - Kısaltmalar ve semboller: `kisaltmalar.tex` ve `semboller.tex` basit bir tablo. Şablonun listesi başka
     bir biçimdeyse (ör. `\item[CNN]`), satırları o biçime çevirin.
5. Kapak: başlık, ekip, numaralar ve danışman `main.tex` içindeki `titlepage` bölümünde. Şablonun kapak
   alanlarına aynı bilgileri girin. Eş danışman yoksa o satırı silin.

## Rapordaki sayıların kaynağı

Hiçbir sayı elle yazılmadı. Tamamı `kaynak/` altındaki deney çıktılarından alındı:

| Rapordaki yer | Kaynak |
|---|---|
| Veri tabloları, süre ve dolgu oranları, şekiller | `kaynak/veri_ozeti.md` (notebook 03) |
| Dolgu karşılaştırması ve ilk sonuçlar (SVM) | `kaynak/svm_dolgu_*` (notebook 04) |
| Dolgu karşılaştırması ve ilk sonuçlar (CNN), eğitim eğrisi | `kaynak/cnn_dolgu_*` (notebook 05) |
| Gürültülü koşullar (Tablo 10), SNR–F1 ve karışıklık matrisi şekilleri | `kaynak/gurultu_*`, `kaynak/cm_*` (notebook 02) |

İlk sonuçlar tablosu (Tablo 9), dolgu karşılaştırmasındaki **tekrar dolgusu** koşulunun sonuçlarıdır.
İkinci dönemde modeller iyileştirilince bu tablo güncellenecek.

## Kaynakça notu

`referanslar.bib`, ara raporun 10 kaynağına ek olarak raporda gerçekten atıf yapılan kaynakları içerir
(veri setleri, yöntemler, standartlar, klip süresi ve uzun kayıt bölümündeki modeller). Fatıma'nın
40 kaynaklık literatür listesiyle birleştirirken aynı çalışmanın iki farklı anahtarla girmemesine
dikkat edin (ör. `mcfee2015`, `pedregosa2011`, `paszke2019`, `abdoli2019`, `mesaros2016`, `mesaros2021`).

## Önizlemeyi derleme

```bash
cd rapor && latexmk -pdf main.tex
```
