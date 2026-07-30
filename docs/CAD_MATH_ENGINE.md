# Global CAD Matematik Motoru

## Amaç

Bir konturu sırayla ve yerel olarak parçalamak yerine, tolerans altındaki bütün
olası `LINE`, `ARC` ve kübik Bézier parçalarını birlikte değerlendirip en düşük
açıklama maliyetli modeli seçmek.

## Model

Yay uzunluğuna göre azaltılmış ve geometrik özellik noktaları korunmuş kontur
örnekleri `p[0] ... p[n]` olsun. Her `(i, j)` aralığı için:

- doğruya maksimum dik uzaklık,
- uç noktaları tam geçen daireye maksimum radyal uzaklık,
- least-squares kübik Bézier nokta uzaklığı

hesaplanır. Hatası `ε` toleransını aşmayan aday, yönlü uygunluk grafında bir
kenardır.

Dinamik programlama:

```text
D[0] = 0
D[j] = min(D[i] + type_cost + 0.04 * (error / ε)^2)
```

Bir elemanlık fark, hata terimindeki küçük farklardan daima daha ağırdır.
`type_cost` değerleri yerel tercihleri belirtir:

- LINE: `1.00`
- ARC: `1.02`
- Cubic: `1.10`

Böylece önce CAD elemanı sayısı, eşitliğe yakın durumlarda analitik sadelik ve
hata minimize edilir.

## Topoloji ve süreklilik

- Keskin köşeler çok ölçekli dönüş açısıyla zorunlu düğüm yapılır.
- Teğet fakat eğriliği süreksiz düz↔yay geçişleri ayrık eğrilik değişimiyle
  örnek kümesine eklenir.
- ARC çemberi ilk ve son noktadan tam geçer; saat yönü işaretli açı farkında
  korunur. Komşu bağımsız uydurmaların tolerans içindeki mikro-boşluğu kısa
  `LINE` köprüsüyle kapatılarak C0 sürekliliği kesinleştirilir.
- Yapay kapalı-kontur dikişinde bölünen eşdoğrusal LINE parçaları birleştirilir.
- Sonuç kaynak kontura karşı simetrik maksimum sapma testinden tekrar geçer.
- Yazılmış DXF tekrar okunur; `LINE`, bulge `LWPOLYLINE`, `ARC`, `CIRCLE`,
  `ELLIPSE` ve `SPLINE` düzleştirilip iç modelle çift yönlü p95/maksimum
  mesafe, sınır kutusu ve kopuk uç açısından karşılaştırılır.
- Global çözüm bulunamazsa Schneider Bézier ve kontrollü polyline emniyet
  katmanları kullanılır.

## DXF temsili

- Tam daire/elips: native `CIRCLE` / `ELLIPSE`
- Bağlı LINE+ARC zinciri: bulge değerli tek `LWPOLYLINE`
- Ardışık kübikler: iç knot çokluğu üç olan tek clamped `SPLINE`
- Lazer profili: kapalı R12 polyline

## Kaynak yaklaşım ve araştırmalar

- Peter Selinger, Potrace: köşe analizi ve komşu Bézier segmentlerini tolerans
  altında global birleştirme:
  <https://potrace.sourceforge.net/potrace.pdf>
- Horng ve Li, dijital eğrilerin doğru ve dairesel yaylarla dinamik programlama
  tabanlı uydurulması:
  <https://doi.org/10.1016/S0167-8655(00)00104-5>
- Gribov, segment ve yaylarla optimal polyline sıkıştırması:
  <https://arxiv.org/abs/1811.05659>
- He, Kang ve Morel, bölge birleştirme ile topoloji-korumalı vektörleştirme:
  <https://arxiv.org/abs/2409.15940>

Bu uygulamadaki kod bu kaynaklardan kopyalanmamıştır; üretim toleransı, renk
katmanları ve DXF varlık modeli için bağımsız uygulanmıştır.
