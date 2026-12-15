# Sunum Konuşma Metni

Toplam hedef: slaytlar 1–8 ~5:30, geçiş + canlı demo ~2:15, kapanış ~45 sn → **yaklaşık 8:30** (hoca sınırı 10 dk). Zamanlar kümülatif; konuşma hızı ~135 kelime/dk.

Konuşmacı dağılımı (değiştirilebilir): Yusuf 1–3, Hüseyin 4–6, Ahmet Yasin 7–8; slayt 9 kısa geçiş (Ahmet Yasin) ve canlı demo üçü birlikte: Tahmin sekmesi Ahmet Yasin, Senaryo sekmesi Yusuf, Dikkat haritası Hüseyin; slayt 10 kapanış Hüseyin.

## Slayt 1 · Yusuf · 0:00–0:30

Merhaba hocam, merhaba arkadaşlar. Biz Yusuf, Hüseyin Melih ve Ahmet Yasin. Dönem projemizde İstanbul'daki raylı sistem hatlarının saatlik yolcu sayısını bir gün önceden tahmin eden derin öğrenme modelleri geliştirdik. Ekrandaki görev dağılımına bakarsanız: ben veri hattını ve ön işlemeyi yaptım, Hüseyin LSTM ve Transformer modellerini eğitip değerlendirdi, Ahmet Yasin klasik tabanları, demoyu ve raporu hazırladı. Önce problemle başlayalım.

## Slayt 2 · Yusuf · 0:30–1:20

Soru şu: yarın akşam altıda Marmaray'da kaç kişi olacak? Sefer sıklığı, vagon sayısı, personel planı hep saatlik talebe göre yapılıyor, o yüzden önceden bilmek değerli. Biz son yedi günü, yani 168 saati görüp sonraki 24 saati tahmin ediyoruz. Veriyi İBB Açık Veri Portalı'ndan aldık: dokuz hat, yaklaşık iki buçuk milyar geçiş. Ham veri 45 gigabayttı, hat ve saat bazında toplayınca küçüldü. Grafikte iş gününde sabah ve akşam iki zirve var, pazar günü daha düz. Veride 89 günlük boşluk vardı; bunları doldurmadık, bu günleri içeren pencereleri çıkardık. Bölmeyi zamana göre yaptık: 2022'den 2023 ortasına eğitim, 2023'ün ikinci yarısı doğrulama, 2024 test. Rastgele bölmedik, çünkü zaman serisinde bu geleceği sızdırır.

## Slayt 3 · Yusuf · 1:20–2:00

Literatürde altı yaklaşım ailesi var. SARIMA gibi istatistiksel yöntemler yorumlanabilir ama doğrusal. Gradient boosting hızlı ve güçlü, fakat zamansal özellikleri elle çıkarmak gerekiyor. LSTM ardışık yapıyı öğreniyor; encoder-decoder ve attention ile de çok adımlı tahmin ve yorumlanabilirlik geliyor. Transformer uzun bağlamı paralel işliyor ama çok veri istiyor ve basit modellere üstünlüğü tartışmalı. Graf tabanlı modeller istasyon düzeyi veri istiyor, bizde hat düzeyi olduğu için kapsam dışı bıraktık. Biz sağ üstte işaretli olanları, yani GBM, LSTM-attention ve Transformer'ı denedik; yanına MLP ve iki basit taban ekledik. Bu literatürden çıkardığımız iki dersi Hüseyin anlatacak.

## Slayt 4 · Hüseyin · 2:00–2:35

Teşekkürler Yusuf. Literatürden iki ders çıkardık. Birincisi: haftalık tekrarı güçlü serilerde geçen haftanın aynı saati çok güçlü bir taban. O yüzden modele yarının yolcusunu sıfırdan değil, geçen haftaya göre farkı olarak tahmin ettiriyoruz. İkincisi: tatil ve hava durumu önceden bilinen şeyler, bunları gelecek 24 saat için modele doğrudan veriyoruz. Ayrıca tek bir global model var; hat bilgisi embedding ile giriyor ve her pencere kendi ortalamasına bölünüyor. Şimdi bu tasarımın mimariye nasıl döküldüğüne bakalım.

## Slayt 5 · Hüseyin · 2:35–3:20

Ana modelimiz LSTM Seq2Seq ve Luong dikkat. İki katmanlı bir LSTM kodlayıcı geçmiş 168 saati okuyor. İki katmanlı çözücü ise gelecek 24 saatin bilinen özelliklerini, yani tatil, hava ve saat bilgisini okuyor. Dikkat mekanizması her gelecek saat için geçmişin hangi saatlerine bakacağını seçiyor ve çıktı, geçen haftanın aynı saatine eklenen düzeltme oluyor. Bu mimariyi seçtik çünkü zaman serisinin ardışık yapısına uygun, dikkat ağırlıkları yorumlanabilir ve çözücü otoregresif olmadığı için hata birikmiyor. Karşılaştırma için bir de Transformer kodlayıcı ve MLP kurduk.

## Slayt 6 · Hüseyin · 3:20–3:55

Eğitimde kayıp olarak L1 kullandık; bayram gibi aykırı günlerde MSE'ye göre daha dayanıklı ve metriğimiz WAPE ile uyumlu. Optimizer AdamW, kosinüs öğrenme oranı, batch 256, en fazla 15 epok; doğrulama dört epok iyileşmezse erken durduruyoruz. Her modeli üç farklı tohumla eğitip ortalama ve standart sapmayı raporladık. Soldaki eğrilerde LSTM'in doğrulama kaybı altıncı epok civarında platoya giriyor, erken durdurma bu noktada en iyi ağırlığı alıyor. Model seçimini ve ayarları doğrulama setiyle yaptık, test sonuçlarına bakarak ayar yapmadık. Sonuçları Ahmet Yasin anlatacak.

## Slayt 7 · Ahmet Yasin · 3:55–4:35

Teşekkürler Hüseyin. Sonuçlara geçelim. Ana metriğimiz WAPE, çünkü gece saatlerinde gerçek değer sıfıra yakın olduğu için MAPE kararsız kalıyor. Test dönemi 2024 Ocak'tan Temmuz'a kadar. Mevsimsel naif taban yüzde 12,7 hata yapıyor. LSTM ve dikkat yüzde 9,15 ile en iyisi: hata yüzde 27,9 azaldı, ortalama hata saatte 1.187 geçiş. Ama dürüst olalım, gradient boosting yüzde 9,19 ile çok yakın; aradaki fark tohumlar arasındaki oynaklığın içinde kalıyor. Asıl farkın nerede açıldığını hata analizinde görüyoruz.

## Slayt 8 · Ahmet Yasin · 4:35–5:30

Hata analizine bakınca, normal iş gününde GBM ile LSTM neredeyse aynı: yüzde 7,7 ve 7,9. Ama resmi tatil ve arife günlerinde naif taban yüzde 45 hata yapıyor, GBM 21,7, LSTM 19,6. Yani derin modelin değeri takvim olaylarında ortaya çıkıyor. Sağdaki grafik Marmaray'ın Ramazan Bayramı haftası: kesikli çizgi geçen haftayı kopyalıyor ve bayramı kaçırıyor, yeşil çizgi, yani LSTM, gerçeği izliyor. Ablasyonu Transformer'da ve tek tohumla yaptık: tatil ve okul özelliklerini çıkarınca hata belirgin artıyor, hava özelliklerini çıkarınca daha az. Slayttaki yüzde 9,67 üç tohum ortalaması, aynı tohumdaki tam model yüzde 9,53. En kötü günlerimiz 1 Mayıs, yılbaşı ve Kurban Bayramı; eğitimde her bayramdan sadece bir iki örnek var.

## Slayt 9 · Ahmet Yasin (kısa geçiş) + canlı demo: Ahmet Yasin, Yusuf, Hüseyin · 5:30–7:45

[Ahmet Yasin · 5:30–5:45]
Şimdi bunu canlı görelim. Gradio ile hazırladığımız demonun üç sekmesi var: Tahmin'i ben, Senaryo'yu Yusuf, Dikkat haritasını Hüseyin gösterecek. Tarayıcıya geçiyorum.

— Canlı demo (tarayıcıda; toplam ~2 dk) —

[5:45 · Ahmet Yasin · Tahmin sekmesi · ~40 sn] Hat Marmaray, gün 10 Nisan 2024, Ramazan Bayramı; arayüz bu seçimle açılıyor. "Tahmin et"e basıyorum. Siyah çizgi gerçek değer, modelin görmediği kısım. Kesikli gri çizgi geçen haftanın aynı günü, yani taban: bayramı kaçırıyor. Renkli çizgiler modellerimiz, gerçeğe çok daha yakın. Günlük hatalar tabloda. Senaryoyu Yusuf gösterecek.

[6:25 · Yusuf · Senaryo sekmesi · ~50 sn] Teşekkürler Ahmet Yasin. Burada "ya şöyle olsaydı?" diye soruyoruz; tatil ve hava özelliklerini ben hazırlamıştım. Hattı M2, günü normal bir iş günü olan 5 Mart Salı yapıyorum, model LSTM. "Bu gün resmi tatil olsun"u işaretleyip çalıştırıyorum: sabahki işe gidiş zirvesi neredeyse yarıya iniyor, günlük toplam yaklaşık yüzde 24 düşüyor. Şimdi tatili kaldırıp yağışı artırıyorum: toplam yaklaşık yüzde 16 düşüyor. Model havaya da tepki veriyor, ama tatil bilgisi daha belirleyici. Son sekmeyi Hüseyin gösterecek.

[7:15 · Hüseyin · Dikkat haritası · ~30 sn] Teşekkürler Yusuf. "Göster"e basıyorum. Burada LSTM'in her tahmin saatinde geçmiş 168 saatin hangisine baktığını görüyoruz. Dikkat beklediğimizden dağınık; geçen haftanın değerini modele zaten artık yapısıyla verdiğimiz için onu yeniden aramasına gerek kalmıyor. Demoyu burada bitirip son slayta dönüyorum.

## Slayt 10 · Hüseyin · 7:45–8:30

Özetle: 2022'den 2024'e dokuz raylı hat için LSTM-dikkat ve Transformer kurduk, hatayı mevsimsel tabana göre yüzde 27,9 azalttık. Sınırlılıklarımız da var: hava değerleri gerçekleşen değerler, yani kusursuz hava tahmini varsaydık; bayramdan çok az örnek var; maç, grev, arıza gibi plansız olaylar veride yok; LSTM ile GBM farkı küçük. Sonraki adımda hava tahmin hatasını eklemek ve istasyon düzeyinde graf modelleri denemek istiyoruz. Kod, veri ve rapor GitHub'da. Dinlediğiniz için teşekkür ederiz hocam, sorularınızı alabiliriz.

---

## Demo öncesi prova listesi

- `uv run python app.py` önceden açık, tarayıcıda http://127.0.0.1:7860
- Tahmin: MARMARAY + 2024-04-10 (varsayılan açılış)
- Senaryo (Yusuf): hat M2, gün 2024-03-05 (Salı), LSTM, "resmi tatil olsun" → günlük toplam yaklaşık %-24, sabah (07–09) zirvesi yaklaşık %-48 (doğrulandı). Sonra tatili kaldır, yağış 10 mm → toplam yaklaşık %-16. Marmaray + 12 Mart'ta toplam neredeyse sabit (-%0,4), 16 Nisan'da ise artar (+%29, önceki hafta arife): demoda gösterme
- Dikkat haritası (Hüseyin): dağınık görünür, tek bir odak (−168) yoktur; konuşma metni bunu dürüstçe söylüyor. Hat seçimi tüm sekmelerde ortak: senaryodan sonra M2 kalır, sorun değil

## Olası sorular

- **Neden GBM yerine derin model?** Tatil/arife günlerinde LSTM %19,6, GBM %21,7. Ayrıca çok adımlı çıktı ve dikkat ile yorumlanabilirlik. Normal günlerde fark yok, dürüstçe söyleriz.
- **Neden MAPE değil?** Gece saatlerinde gerçek değer sıfıra yakın, MAPE patlar.
- **Veri sızıntısı var mı?** Bölme kronolojik, hiperparametre ve erken durdurma doğrulama setiyle, test eğitimde hiç görülmedi. Normalizasyon pencerenin kendi geçmişiyle. Dürüst not: küçük bir sınır taşması var, son doğrulama penceresinin 24 saatlik hedefi testin ilk ~22 saatine (1 Ocak) uzanıyor; etkisi ihmal edilebilir düzeyde.
- **Hava verisi gerçek değer mi?** Evet, gerçekleşen değerler; kusursuz hava tahmini varsayımı, sınırlılık olarak söylüyoruz.
- **LSTM ile GBM farkı anlamlı mı?** Hayır: genel WAPE'de fark (0,04 puan) LSTM'in tohumlar arası std'sinden (0,20) küçük; RMSE ve günlük toplamda GBM daha iyi. Derin modelin farkı tatil/arife günlerinde.
- **Dikkat neden dağınık, "yorumlanabilir" demediniz mi?** Geçen haftanın değeri artık yapısıyla doğrudan veriliyor, dikkatin onu bulması gerekmiyor. Yorumlanabilirlik beklediğimizden sınırlı çıktı, sınırlılık olarak söylüyoruz.
- **Doğrulama hatası (%5,5) neden testten (%9,2) düşük?** Doğrulama dönemi (2023'ün 2. yarısı) neredeyse hiç bayram/arife içermiyor (4 tatil, 0 arife); test dönemi yılbaşı, iki bayram ve 1 Mayıs'ı içeriyor.
- **Tatil senaryosunda Marmaray'da toplam neden düşmüyor?** Tatilde sabah zirvesi eriyor ama öğlen saatleri artıyor, toplam yaklaşık sabit kalıyor; bu yüzden demoda M2'yi kullanıyoruz.
