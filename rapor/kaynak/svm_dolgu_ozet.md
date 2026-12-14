# Dolgu yöntemi karşılaştırması (SVM, temiz veri, 5 tur, % ortalama ± std)

Dolgulu (2 sn'den kısa) klip: 1015 / 3232

| Ölçüt | zero | repeat | zero->repeat |
|---|---|---|---|
| Doğruluk | 78.3 ± 1.4 | 75.8 ± 1.4 | 73.6 ± 1.9 |
| Makro F1 | 77.0 ± 1.7 | 74.7 ± 1.1 | 71.3 ± 3.1 |
| F1 Silah | 81.7 ± 3.2 | 78.7 ± 2.1 | 75.1 ± 3.5 |
| F1 Cam | 78.4 ± 3.7 | 77.7 ± 1.8 | 74.7 ± 3.8 |
| F1 Çığlık | 70.1 ± 6.4 | 67.3 ± 5.5 | 60.6 ± 6.2 |
| F1 Normal | 77.9 ± 2.1 | 75.1 ± 2.7 | 74.8 ± 1.6 |
| Yanlış alarm (normal) | 24.1 ± 6.1 | 25.3 ± 7.8 | 18.6 ± 4.4 |
| Doğruluk: dolgulu klipler | 81.0 ± 3.7 | 78.9 ± 2.3 | 65.7 ± 6.4 |
| Doğruluk: dolgusuz klipler | 77.1 ± 1.0 | 74.4 ± 2.1 | 77.1 ± 1.0 |

## Yorum için sayılar
- repeat − zero (makro F1): -2.3 puan
- zero modelinin tekrar dolgulu testte kaybı: -5.7 puan (büyük düşüş = model sessizlik ipucuna dayanıyor)
