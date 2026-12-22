# Sunum Konuşma Metni

Metin slayt notlarıyla aynıdır. [Köşeli parantez] içindekiler okunmaz.

## Slayt 1

YUSUF — 0:00–0:35

Merhaba hocam, merhaba arkadaşlar. Biz Yusuf, Hüseyin Melih ve Ahmet Yasin.

Dönem projemizde, İstanbul'daki raylı sistem hatlarının saatlik yolcu sayısını tahmin ettik. Bunu bir gün önceden yapan derin öğrenme modelleri geliştirdik.

Görev dağılımımız ekranda. Ben veri hattını ve ön işlemeyi yaptım. Hüseyin, LSTM ve Transformer modellerini eğitip değerlendirdi. Ahmet Yasin de klasik tabanları, demoyu ve raporu hazırladı.

Önce problemle başlayalım.

[SLAYTI DEĞİŞTİR]

## Slayt 2

YUSUF — 0:35–1:30

Sorumuz şu: Yarın akşam altıda Marmaray'da kaç kişi olacak? Sefer, vagon ve personel planı saatlik talebe göre yapılıyor. O yüzden bunu önceden bilmek değerli.

Biz son yedi günü, yani 168 saati görüyoruz. Sonraki 24 saati tahmin ediyoruz.

Veriyi İBB Açık Veri Portalı'ndan aldık. Dokuz hat ve yaklaşık iki buçuk milyar geçiş var.

Grafikte iş gününde iki zirve görüyoruz: sabah ve akşam. Pazar günü daha düz.

Veride 89 günlük boşluk vardı. Bunları uydurup doldurmadık. Bu günleri içeren parçaları çıkardık.

Veriyi zamana göre böldük. 2022'den 2023 ortasına kadar eğitim, 2023'ün ikinci yarısı doğrulama, 2024 ise test. Rastgele bölmedik, çünkü o zaman model geleceği görmüş olurdu.

[SLAYTI DEĞİŞTİR]

## Slayt 3

YUSUF — 1:30–2:15

Literatürde altı yöntem ailesi var.

SARIMA gibi istatistiksel yöntemler yorumlanabilir, ama doğrusal. Gradient boosting hızlı ve güçlü. Fakat zamanla ilgili bilgileri elle hazırlamak gerekiyor.

LSTM veriyi sırayla okuyup öğreniyor. Dikkat mekanizması eklenince birçok saati birden tahmin etmek kolaylaşıyor.

Transformer uzun geçmişe bakabiliyor, ama çok veri istiyor. Graf modeller ise istasyon verisi istiyor. Bizde hat düzeyinde veri var, o yüzden onları kapsam dışı bıraktık.

Biz, üzerinde “BİZDE” yazanları kullandık. Yanına MLP ve iki basit taban ekledik.

Bu literatürden iki ders çıkardık. Onları Hüseyin anlatacak.

[SLAYTI DEĞİŞTİR]

## Slayt 4

HÜSEYİN — 2:15–3:00

Teşekkürler Yusuf. Literatürden iki ders çıkardık.

Birinci ders şu: Yolcu sayısı haftadan haftaya kendini tekrar ediyor. O yüzden “geçen haftanın aynı saati” çok güçlü bir basit tahmin. Biz de modele yarını sıfırdan tahmin ettirmiyoruz. Geçen haftaya göre farkı tahmin ettiriyoruz.

İkinci ders şu: Tatil ve hava durumu önceden bilinen şeyler. Bunları gelecek 24 saat için modele doğrudan veriyoruz.

Ayrıca her hat için ayrı model kurmadık. Tek bir ortak model var. Hangi hat olduğunu da girdi olarak alıyor.

Şimdi bunun mimariye nasıl döküldüğüne bakalım.

[SLAYTI DEĞİŞTİR]

## Slayt 5

HÜSEYİN — 3:00–3:40

Ana modelimiz, Luong dikkatli bir LSTM Seq2Seq.

Üstteki kodlayıcı geçmiş 168 saati okuyor. Alttaki çözücü, gelecek 24 saatin bilinen bilgilerini okuyor. Bunlar tatil, hava ve saat.

Dikkat mekanizması, her gelecek saat için geçmişin hangi saatlerine bakılacağını seçiyor. Çıkan düzeltmeyi geçen haftanın aynı saatine ekliyoruz.

Bu yapıyı üç nedenle seçtik. Zaman sırasına uygun. Dikkat ağırlıkları incelenebiliyor. Ve 24 saati tek seferde ürettiği için hata birikmiyor.

Karşılaştırma için bir de Transformer ve MLP kurduk.

[SLAYTI DEĞİŞTİR]

## Slayt 6

HÜSEYİN — 3:40–4:20

Eğitimde kayıp fonksiyonu olarak L1 kullandık. Bayram gibi aykırı günlere daha dayanıklı. Metriğimiz WAPE ile de uyumlu.

Optimizer olarak AdamW kullandık. Batch 256, en fazla 15 epok. Doğrulama hatası dört epok iyileşmezse eğitimi durduruyoruz. Böylece ezberlemeyi önlüyoruz.

Her modeli üç farklı tohumla, yani üç farklı başlangıçla eğittik. Sonuçlarda bunların ortalamasını verdik.

Soldaki eğrilerde LSTM'in doğrulama hatası altıncı epok civarında düzleşiyor.

Ayarları ve model seçimini doğrulama setiyle yaptık. Test sonuçlarına bakarak ayar yapmadık.

Sonuçları Ahmet Yasin anlatacak.

[SLAYTI DEĞİŞTİR]

## Slayt 7

AHMET YASİN — 4:20–5:00

Teşekkürler Hüseyin. Sonuçlara geçelim.

Ana metriğimiz WAPE. Toplamda yüzde kaç yanıldığımızı gösteriyor. Küçük olan iyi. Test dönemimiz 2024 Ocak'tan Temmuz'a kadar.

Geçen haftayı kopyalayan basit taban yüzde 12,7 hata yapıyor. Bizim LSTM modelimiz yüzde 9,15 ile en iyisi.

Yani hata, tabana göre yüzde 27,9 azaldı. Ortalama hata saatte 1.187 geçiş.

Ama dürüst olalım. Gradient boosting yüzde 9,19 ile çok yakın. Aradaki fark, tohumlar arasındaki oynamanın içinde kalıyor.

Asıl farkın nerede açıldığını şimdi göreceğiz.

[SLAYTI DEĞİŞTİR]

## Slayt 8

AHMET YASİN — 5:00–6:00

Normal iş gününde gradient boosting ile LSTM neredeyse aynı. Biri yüzde 7,7, diğeri yüzde 7,9.

Ama resmi tatil ve arife günlerinde tablo değişiyor. Basit taban yüzde 45 hata yapıyor. Gradient boosting 21,7, LSTM ise 19,6. Yani derin modelin değeri tatillerde ortaya çıkıyor.

Sağdaki grafik Marmaray'ın Ramazan Bayramı haftası. Kesikli çizgi geçen haftayı kopyalıyor ve bayramı kaçırıyor. Yeşil çizgi, yani LSTM, gerçeği izliyor.

Altta bir deneme daha var. Transformer'dan tatil ve okul bilgisini çıkarınca hata belirgin artıyor. Hava bilgisini çıkarınca daha az artıyor. Bu denemeyi tek tohumla yaptık.

En zor günlerimiz 1 Mayıs, yılbaşı ve Kurban Bayramı. Çünkü eğitimde bu günlerden çok az örnek var.

Şimdi özet için sözü Hüseyin'e bırakıyorum.

[SLAYTI DEĞİŞTİR]

## Slayt 9

HÜSEYİN — 6:00–6:45

Teşekkürler Ahmet Yasin. Kısaca özetleyeyim.

Dokuz raylı hat için LSTM-dikkat ve Transformer modellerini kurduk. Hatayı basit tabana göre yüzde 27,9 azalttık.

Sınırlılıklarımız da var. Hava için gerçekleşen değerleri kullandık. Yani hava tahminini kusursuz varsaydık. Bayramlardan çok az örnek var. Maç, grev, arıza gibi plansız olaylar veride yok. LSTM ile gradient boosting arasındaki fark da küçük.

Sonraki adımda hava tahmininin hatasını eklemek istiyoruz. İstasyon düzeyinde graf modelleri de denemek istiyoruz.

Kod, veri ve rapor GitHub'da.

Son olarak Yusuf kısa bir canlı demo gösterecek.

[SLAYTI DEĞİŞTİR]

## Slayt 10

YUSUF — 6:45–7:35

Teşekkürler Hüseyin. Modeli kısaca canlı görelim.

[EKRAN PAYLAŞIMINDA TARAYICI SEKMESİNE GEÇ]

[“Tahmin” SEKMESİNDE “Hazır örnek” DÜĞMESİNE BAS]

Marmaray'da bayram günü: Siyah çizgi gerçek, yeşil çizgi bizim modelimiz. Geçen haftayı kopyalamak yüzde 44 yanılıyor, modelimiz yüzde 11.

[“Senaryo: ya ... olsaydı?” SEKMESİNDE “1 · Tatil olsaydı” DÜĞMESİNE BAS]

Normal bir salı günü tatil olsaydı, modele göre yolcu yaklaşık yüzde 24 azalırdı.

[“Dikkat haritası” SEKMESİNDE “Hazır örnek” DÜĞMESİNE BAS]

Burada da modelin geçmişte nereye baktığını görüyoruz. Bu örnekte en çok bir önceki pazara bakmış.

[SUNUMA DÖN]

Dinlediğiniz için teşekkür ederiz. Sorularınızı alabiliriz.
