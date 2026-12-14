# Sonuclar (5 kat, ortalama ± std, %)

| Model | Kosul | Dogruluk | Dogruluk (dolgusuz) | Makro F1 | Duyarlilik silah | Duyarlilik cam | Duyarlilik ciglik | Normal->tehlike |
|---|---|---|---|---|---|---|---|---|
| CNN | temiz | 88.0 ± 1.1 | 87.4 ± 0.8 | 87.2 ± 0.8 | 88.1 ± 4.7 | 90.6 ± 4.0 | 81.0 ± 8.4 | 11.1 ± 2.4 |
| CNN | 20dB | 80.9 ± 1.1 | 83.2 ± 1.2 | 78.6 ± 2.4 | 69.9 ± 5.5 | 84.5 ± 3.7 | 57.7 ± 14.0 | 7.7 ± 3.2 |
| CNN | 10dB | 72.9 ± 2.9 | 78.2 ± 3.7 | 67.9 ± 5.2 | 56.2 ± 8.2 | 69.0 ± 3.9 | 39.2 ± 14.9 | 6.6 ± 2.9 |
| SVM | temiz | 78.3 ± 1.2 | 77.1 ± 0.9 | 77.0 ± 1.6 | 85.9 ± 2.6 | 81.6 ± 5.6 | 65.7 ± 8.8 | 24.1 ± 5.5 |
| SVM | 20dB | 67.6 ± 1.9 | 73.3 ± 1.7 | 62.8 ± 3.7 | 58.9 ± 4.5 | 50.0 ± 9.8 | 40.9 ± 9.3 | 13.8 ± 3.4 |
| SVM | 10dB | 60.0 ± 1.4 | 68.1 ± 1.6 | 48.5 ± 2.8 | 46.9 ± 5.3 | 28.3 ± 5.2 | 18.1 ± 8.1 | 9.6 ± 3.3 |

# Basari kriterleri

En iyi model (temiz makro F1): **CNN**

| No | Kriter | Deger | Durum |
|---|---|---|---|
| BK-1 | Temiz dogruluk >= %90 | 88.0 | KALDI |
| BK-2 | Makro F1 >= %85 | 87.2 | GECTI |
| BK-3 | Her tehlike sinifinda duyarlilik >= %90 | 81.0 | KALDI |
| BK-4 | Her tehlike sinifinda kesinlik >= %85 | 82.1 | KALDI |
| BK-5 | Normal->tehlike orani <= %5 | 11.1 | KALDI |
| BK-13 | Makro F1 std <= 3 puan | 0.8 | GECTI |
| BK-6 | 10 dB makro F1 kaybi <= 10 puan | 19.3 | KALDI |
| BK-7 | 10 dB tehlike duyarliligi >= %80 | 39.2 | KALDI |
| BK-8 | 2 model x 3 kosul | 6 | GECTI |
