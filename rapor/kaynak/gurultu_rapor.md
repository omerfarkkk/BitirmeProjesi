# Sonuclar (5 kat, ortalama ± std, %)

| Model | Kosul | Dogruluk | Makro F1 | Duyarlilik silah | Duyarlilik cam | Duyarlilik ciglik | Normal->tehlike |
|---|---|---|---|---|---|---|---|
| CNN | temiz | 86.1 ± 2.0 | 85.6 ± 2.2 | 89.0 ± 4.5 | 88.6 ± 5.5 | 84.6 ± 6.4 | 16.3 ± 2.5 |
| CNN | 20dB | 80.9 ± 3.7 | 78.8 ± 5.7 | 78.4 ± 5.7 | 78.3 ± 7.1 | 64.5 ± 19.1 | 12.6 ± 2.9 |
| CNN | 10dB | 72.3 ± 4.7 | 65.8 ± 9.3 | 63.1 ± 9.1 | 58.2 ± 8.1 | 38.8 ± 23.9 | 8.8 ± 3.8 |
| SVM | temiz | 75.8 ± 1.3 | 74.7 ± 1.0 | 81.9 ± 3.7 | 78.6 ± 2.8 | 63.0 ± 10.8 | 25.3 ± 7.0 |
| SVM | 20dB | 69.1 ± 0.6 | 65.9 ± 1.6 | 66.2 ± 7.5 | 56.6 ± 2.8 | 45.2 ± 8.5 | 18.0 ± 3.5 |
| SVM | 10dB | 62.0 ± 1.0 | 53.7 ± 2.8 | 56.2 ± 8.9 | 39.6 ± 2.6 | 22.5 ± 10.1 | 15.6 ± 3.5 |

# Basari kriterleri

En iyi model (temiz makro F1): **CNN**

| No | Kriter | Deger | Durum |
|---|---|---|---|
| BK-1 | Temiz dogruluk >= %90 | 86.1 | KALDI |
| BK-2 | Makro F1 >= %85 | 85.6 | GECTI |
| BK-3 | Her tehlike sinifinda duyarlilik >= %90 | 84.6 | KALDI |
| BK-4 | Her tehlike sinifinda kesinlik >= %85 | 79.1 | KALDI |
| BK-5 | Normal->tehlike orani <= %5 | 16.3 | KALDI |
| BK-13 | Makro F1 std <= 3 puan | 2.2 | GECTI |
| BK-6 | 10 dB makro F1 kaybi <= 10 puan | 19.8 | KALDI |
| BK-7 | 10 dB tehlike duyarliligi >= %80 | 38.8 | KALDI |
| BK-8 | 2 model x 3 kosul | 6 | GECTI |
