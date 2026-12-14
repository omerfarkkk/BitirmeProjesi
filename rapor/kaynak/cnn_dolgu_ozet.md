# Dolgu yöntemi karşılaştırması (CNN, temiz veri, % ortalama ± std)

Tamamlanan tur: 5 / 5. Dolgulu (2 sn'den kısa) klip: 1015 / 3232

| Ölçüt | zero | repeat | zero->repeat |
|---|---|---|---|
| Doğruluk | 86.5 ± 2.5 | 86.1 ± 2.2 | 85.7 ± 2.6 |
| Makro F1 | 86.1 ± 2.5 | 85.6 ± 2.4 | 85.5 ± 2.8 |
| F1 Silah | 87.3 ± 4.6 | 86.8 ± 4.2 | 85.3 ± 4.4 |
| F1 Cam | 89.6 ± 4.4 | 88.4 ± 4.1 | 88.9 ± 5.3 |
| F1 Çığlık | 81.3 ± 1.3 | 81.3 ± 5.9 | 82.2 ± 1.8 |
| F1 Normal | 86.1 ± 1.5 | 85.9 ± 1.7 | 85.6 ± 1.6 |
| Yanlış alarm (normal) | 15.8 ± 2.3 | 16.3 ± 2.8 | 14.0 ± 2.3 |
| Doğruluk: dolgulu klipler | 87.9 ± 3.5 | 88.7 ± 4.7 | 85.5 ± 4.6 |
| Doğruluk: dolgusuz klipler | 85.8 ± 2.0 | 84.8 ± 1.6 | 85.8 ± 2.0 |

## Yorum için sayılar
- repeat − zero (makro F1): -0.5 puan
- zero modelinin tekrar dolgulu testte kaybı: -0.6 puan (büyük düşüş = model sessizlik ipucuna dayanıyor)
- Seçilen epoch (ortalama): {'repeat': 12.2, 'zero': 16.8, 'zero->repeat': 16.8}
