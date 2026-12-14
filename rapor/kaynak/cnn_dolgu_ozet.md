# Dolgu yöntemi karşılaştırması (CNN, temiz veri, % ortalama ± std)

Tamamlanan tur: 5 / 5. Dolgulu (2 sn'den kısa) klip: 1015 / 3232

| Ölçüt | zero | repeat | zero->repeat |
|---|---|---|---|
| Doğruluk | 88.0 ± 1.2 | 87.4 ± 0.8 | 87.2 ± 1.7 |
| Makro F1 | 87.2 ± 0.9 | 86.8 ± 1.0 | 86.4 ± 1.2 |
| F1 Silah | 89.4 ± 2.8 | 88.0 ± 3.7 | 88.0 ± 3.9 |
| F1 Cam | 90.1 ± 4.1 | 89.5 ± 1.7 | 89.7 ± 4.0 |
| F1 Çığlık | 81.3 ± 5.8 | 82.5 ± 4.8 | 80.5 ± 6.5 |
| F1 Normal | 88.0 ± 1.4 | 87.3 ± 0.9 | 87.3 ± 1.9 |
| Yanlış alarm (normal) | 11.1 ± 2.7 | 12.9 ± 2.9 | 10.5 ± 3.2 |
| Doğruluk: dolgulu klipler | 89.3 ± 2.7 | 88.8 ± 2.9 | 86.7 ± 4.2 |
| Doğruluk: dolgusuz klipler | 87.4 ± 0.9 | 86.7 ± 1.5 | 87.4 ± 0.9 |

## Yorum için sayılar
- repeat − zero (makro F1): -0.4 puan
- zero modelinin tekrar dolgulu testte kaybı: -0.8 puan (büyük düşüş = model sessizlik ipucuna dayanıyor)
- Seçilen epoch (ortalama): {'repeat': 21.0, 'zero': 24.2, 'zero->repeat': 24.2}
