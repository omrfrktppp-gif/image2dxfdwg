# Image2DXFDWG

Logo ve raster görselleri lazer kesim, gravür ve CAD iş akışları için ölçülü,
katmanlı DXF/SVG geometrisine dönüştüren Windows masaüstü uygulaması.

## Mevcut yetenekler

- PNG, JPEG, WebP, AVIF, BMP, TIFF ve Windows panosu girdisi
- Windows Gezgini'nden pencerenin tamamına native dosya sürükle-bırak
- EXIF yön düzeltme ve kenar koruyan gürültü temizleme
- Alpha veya Lab renk uzaklığıyla arka plan kaldırma
- Çok renkli logo katmanları ve dış/delik konturları
- LINE, ARC, CIRCLE, ELLIPSE ve güvenli polyline üretimi
- Katmanlı DXF R2018 ve lazer uyumlu R12 çıktısı
- Fiziksel mm ölçülü, `evenodd` delik mantıklı SVG
- Tek dosya veya katman başına ayrı dışa aktarma API'si
- Kesim/gravür işlem türleri, kerf/ofset çekirdeği
- Düğüm taşıma/ekleme/silme için undo/redo komut altyapısı
- Üretim öncesi açık yol, yetersiz düğüm ve öz-kesişim doğrulaması
- Ayrı süreçte çalışan VTracer tabanlı **Logo Akıllı** motoru
- CAD Teknik / Logo Akıllı / iki sonucu karşılaştıran Otomatik motor seçimi
- Her yol için bağımsız maksimum sapma testi ve güvenli polyline düşüşü
- Arka planda çalışan, sürgüler için gecikmeli önizleme
- Dosya açılışında içerik, gürültü, palet ve fiziksel piksel boyuna göre otomatik
  motor/arka plan/renk/detay/CAD toleransı seçimi
- Günlük kullanım için sade **Hızlı**, bütün müdahaleler için **Gelişmiş** sekmesi
- Dosya bırakma kartı, üst işlem çubuğu, canlı durum/ilerleme göstergesi ve
  Raster/CAD/Birlikte önizleme modları
- DXF'i yeniden okuyup gerçek eğrileri örnekleyen ölçü/bbox/kopuk-uç doğrulaması

DWG ile STL/3MF sonraki geliştirme fazlarıdır.

## Kurulum ve çalıştırma

```powershell
python -m pip install -r requirements.txt
python -m app.main
```

Kısayollar: `Ctrl+O` görsel açar, `Ctrl+V` panodan alır, `Ctrl+S` DXF ve
`Ctrl+Shift+S` SVG kaydeder.

## Test

```powershell
python -m pip install -r requirements-dev.txt
python -m ruff check app scripts tests
python -m bandit -r app scripts -c pyproject.toml
python -m pip_audit -r requirements.txt
python -m pytest -q
```

## Derleme

`build_exe.bat` çalıştırıldığında `dist-release/Image2DXFDWG.exe` oluşturulur.

## Kalite motoru v3

- Binary piksel kenarı yerine 0–1 coverage alanı ve Marching Squares kullanılır.
- Kontur koordinatları alt-piksel hassasiyetlidir.
- Detay hassasiyeti gerçek izo-seviyeyi ve akıllı motorun leke/segment eşiklerini
  değiştirir; önizlemede kontur ve DXF varlık sayısı görülebilir.
- CAD toleransı mm cinsinden izin verilen geometrik sapmadır. Küçük değer daha
  sadık ve daha çok eleman, büyük değer daha sade ve daha az eleman üretir.
- Kaynak pikselinin fiziksel mm boyutu ayrıca gösterilir. Ayarlanan tolerans
  piksel boyundan küçükse daire/elips gibi yapısal tanımada raster belirsizlik
  tabanı uygulanır; bu taban artık kullanıcı değerini sessizce değiştirmez.
- Organik eğriler adaptif, hata sınırlı kübik Bézier parçalarına indirgenir.
- Schneider/Newton yeniden-parametreleme uzun yumuşak eğrilerin gereksiz
  bölünmesini azaltır.
- Ana CAD motoru konturu LINE/ARC/kübik adaylarından oluşan uygunluk grafına
  çevirir. Dinamik programlama ve Minimum Description Length maliyeti tolerans
  altında bütün konturun en sade modelini seçer.
- Köşeler çok ölçekli dönüş açısıyla, düz↔yay geçişleri ayrık eğrilik
  değişimiyle korunur. Eski greedy/RDP yalnız global çözüm başarısızsa çalışır.
- Ardışık Bézier parçaları DXF'te kayıpsız tek çok-açıklıklı B-spline olarak,
  LINE+ARC zincirleri bulge değerli tek LWPOLYLINE olarak yazılır.
- Yay yönü iç modelde işaretli tutulur. Saat yönündeki ve tersindeki yaylar
  DXF bulge/SVG sweep'e kayıpsız çevrilir; komşu CAD parçaları C0 sürekliliği
  için ölçülen mikro-köprülerle kesin kapatılır.
- Kısmi kavislerin tam elips sanılması ve dev yarıçaplı sahte yaylar engellenir.
- Kapalı spline, başlangıç noktasını tekrar eden tek fit spline yerine güvenli
  clamped Bézier/B-spline parçaları olarak yazılır.
- `scripts/benchmark_quality.py`, farklı çözünürlüklerin mm sapmasını ölçer.
- `scripts/benchmark_corpus.py`, gerçek logo corpus'unu işler; kaynak/CAD
  bindirmeleri, DXF/SVG dosyaları, 0,5 px probu ve HTML/JSON raporu üretir.

## Mimari

- `app/imaging.py`: dosya/pano alma ve ön işleme
- `app/segmentation.py`: Lab arka plan ve renk katmanlama
- `app/document_pipeline.py`: ortak katmanlı belge üretimi
- `app/model.py`: formatlardan bağımsız üretim geometrisi
- `app/fitting.py`: CAD primitif tanıma
- `app/global_fitting.py`: global DP/MDL LINE-ARC-Bézier optimizasyonu
- `app/smart_vectorizer.py`: yalıtılmış VTracer + SVG/Bézier/CAD köprüsü
- `app/dxf_writer.py`, `app/svg_writer.py`: dışa aktarma
- `app/fabrication.py`: kerf/ofset
- `app/validation.py`: üretim kalite denetimleri
- `app/visual_validation.py`: 0,1 px örneklemeli çift yönlü sınır karşılaştırması
- `app/cad_validation.py`: yazılmış DXF geometrisinin round-trip denetimi
- `app/auto_settings.py`: görüntüye göre güvenli otomatik başlangıç ayarları
- `app/editor.py`: geri alınabilir düğüm düzenleme komutları

## Kalite ilkesi

Kaynak raster, renk maskesi, kontur ve CAD geometrisi ayrı aşamalardır. DXF/SVG
yazıcıları aynı ortak belgeyi tüketir. Böylece formatlar arasında katman, ölçü ve
delik davranışı tutarlı tutulur. Dışa aktarımlar tekrar okunarak test edilir.

Gerçek görsel corpus'u proje dışında tutulur. Yerel kalite raporu
`python scripts/benchmark_corpus.py --corpus C:\path\to\corpus` komutuyla
üretilir; sonuçlar bilerek Git'e eklenmez.

VTracer MIT lisanslıdır; uygulamayla gelen çalıştırıcı ve lisans metni
`third_party/vtracer/` altındadır.

## Görsel doğrulama örnekleri

Camgöbeği çizgiler üretilen CAD sınırlarını gösterir. Zera örnekleri ham logo
değil, eski programın yeşil konturlarını içeren ekran görüntüleridir; bu yeşil
çizgiler raster içeriğinin bir parçası olarak ayrıca algılanır.

| Örnek | Kaynak–CAD bindirmesi | DXF |
|---|---|---|
| Zera tam logo | [PNG](docs/previews/zera-full-overlay.png) | [DXF](https://github.com/omrfrktppp-gif/image2dxfdwg/releases/download/v0.1.0/zera-full.dxf) |
| Zera küçük detay | [PNG](docs/previews/zera-detail-overlay.png) | [DXF](https://github.com/omrfrktppp-gif/image2dxfdwg/releases/download/v0.1.0/zera-detail.dxf) |
| Temiz çizgisel kuş | [PNG](docs/previews/bird-overlay.png) | [DXF](https://github.com/omrfrktppp-gif/image2dxfdwg/releases/download/v0.1.0/bird.dxf) |
| LEGO | [PNG](docs/previews/lego-overlay.png) | [DXF](https://github.com/omrfrktppp-gif/image2dxfdwg/releases/download/v0.1.0/lego.dxf) |
| Toyota | [PNG](docs/previews/toyota-overlay.png) | [DXF](https://github.com/omrfrktppp-gif/image2dxfdwg/releases/download/v0.1.0/toyota.dxf) |

Zera DXF ve SVG dosyalarının tamamı
[tek ZIP paketi](https://github.com/omrfrktppp-gif/image2dxfdwg/releases/download/v0.1.0/zera-dxf-svg-paketi.zip)
olarak da indirilebilir.

## Güvenlik ve katkı

Güvenlik bildirimi için [SECURITY.md](SECURITY.md), geliştirme ve yayın öncesi
kalite kapıları için [CONTRIBUTING.md](CONTRIBUTING.md), paketlenen bileşenler
için [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) dosyalarına bakın.
