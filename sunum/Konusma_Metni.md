# Sunum Konuşma Metni

Toplam hedef: slaytlar ~5:30, canlı demo ~3 dk, kapanış ~45 sn → **yaklaşık 9:25** (hoca sınırı 10 dk). Zamanlar kümülatif; konuşma hızı ~150 kelime/dk.

Konuşmacı dağılımı (görev dağılımına göre, değiştirilebilir): Hüseyin 1–4, Yusuf 5–8, Ahmet Yasin 9–10.

## Slayt 1 · Hüseyin · 0:00–0:30

Merhaba hocam, merhaba arkadaşlar. Biz Hüseyin Melih, Yusuf ve Ahmet Yasin. Derin öğrenme dönem projemizde İstanbul'daki raylı sistemlerin saatlik yolcu sayısını bir gün önceden tahmin etmeye çalıştık. Ekranda görev dağılımımız var: ben veri hattını ve ön işlemeyi yaptım, Yusuf modelleri eğitti ve değerlendirdi, Ahmet Yasin baseline modelleri, demoyu ve raporu hazırladı. Önce problemden başlıyorum.

## Slayt 2 · Hüseyin · 0:30–1:20

Problemimiz şu: yarın akşam altıda Marmaray'da kaç kişi olacak? Sefer sıklığı, vagon sayısı, personel planı hep saatlik talebe göre yapılıyor, o yüzden önceden bilmek önemli. Biz son yedi günü, yani 168 saati görüp sonraki 24 saati tahmin ediyoruz. Veriyi İBB Açık Veri Portalı'ndan aldık: dokuz hat, yaklaşık iki buçuk milyar geçiş. Ham veri 45 gigabayt, hat ve saat bazında toplayınca 70 megabayta indi. Grafikte iş gününde sabah ve akşam iki zirve var, pazar günü ise çok daha düz. Veriyi zamana göre böldük: 2022 başından 2023 ortasına kadar eğitim, 2023'ün ikinci yarısı doğrulama, 2024 test. Rastgele bölmedik, çünkü zaman serisinde bu geleceği sızdırır.

## Slayt 3 · Hüseyin · 1:20–2:00

Literatürde altı yaklaşım ailesi var. SARIMA gibi istatistiksel yöntemler yorumlanabilir ama doğrusal. Gradient boosting hızlı ve güçlü, fakat zamansal özellikleri elle çıkarmak gerekiyor. LSTM ardışık yapıyı öğreniyor; encoder-decoder ve attention ile de çok adımlı tahmin ve yorumlanabilirlik geliyor. Transformer uzun bağlamı paralel işliyor ama çok veri istiyor ve basit modellere üstünlüğü tartışmalı. Graf tabanlı modeller istasyon düzeyi veri istiyor, bizde hat düzeyi olduğu için kapsam dışı bıraktık. Biz sağ üstte işaretli olanları, yani GBM, LSTM-attention ve Transformer'ı denedik; yanına MLP ve iki basit taban ekledik.

## Slayt 4 · Hüseyin · 2:00–2:35

Literatürden iki ders çıkardık. Birincisi: haftalık tekrarı güçlü serilerde geçen haftanın aynı saati çok güçlü bir taban. O yüzden modele değeri sıfırdan tahmin ettirmek yerine, geçen haftaya eklenecek düzeltmeyi öğretiyoruz. İkincisi: tatil ve hava durumu önceden bilinen şeyler, bunları gelecek 24 saat için modele doğrudan veriyoruz. Ayrıca tek bir global model var; hat bilgisi embedding ile giriyor ve her pencere kendi ortalamasına bölünüyor. Model kısmı için sözü Yusuf'a bırakıyorum.

## Slayt 5 · Yusuf · 2:35–3:20

Teşekkürler Hüseyin. Ana modelimiz LSTM Seq2Seq ve Luong dikkat. İki katmanlı bir LSTM kodlayıcı geçmiş 168 saati okuyor. İki katmanlı çözücü ise gelecek 24 saatin bilinen özelliklerini, yani tatil, hava ve saat bilgisini okuyor. Dikkat mekanizması her gelecek saat için geçmişin hangi saatlerine bakacağını seçiyor ve çıktı, geçen haftanın aynı saatine eklenen düzeltme oluyor. Bu mimariyi seçtik çünkü zaman serisinin ardışık yapısına uygun, dikkat ağırlıkları incelenebilir ve çözücü otoregresif olmadığı için hata birikmiyor. Karşılaştırma için bir de Transformer kodlayıcı ve MLP kurduk.

## Slayt 6 · Yusuf · 3:20–3:55

Eğitimde kayıp olarak L1 kullandık; bayram gibi aykırı günlerde MSE'ye göre daha dayanıklı ve metriğimiz WAPE ile uyumlu. Optimizer AdamW, kosinüs öğrenme oranı, batch 256, en fazla 15 epok; doğrulama dört epok iyileşmezse erken durdurma. Her modeli üç farklı tohumla eğittik. Alttaki grafikte LSTM'in doğrulama kaybı altıncı epok civarında platoya giriyor, yani aşırı öğrenmeden önce duruyoruz. Hiperparametre seçimini sadece doğrulama setiyle yaptık, test setine hiç dokunmadık.

## Slayt 7 · Yusuf · 3:55–4:35

Sonuçlara geçelim. Ana metriğimiz WAPE, çünkü gece saatlerinde gerçek değer sıfıra yakın olduğu için MAPE kararsız kalıyor. Test dönemi 2024 Ocak'tan Temmuz'a kadar. Mevsimsel naif taban yüzde 12,7 hata yapıyor. LSTM ve dikkat yüzde 9,15 ile en iyisi, yani hata yüzde 27,9 azaldı. Ama dürüst olmak gerekirse gradient boosting yüzde 9,19 ile çok yakın, aradaki fark seed değişimi kadar. Asıl farkın nerede açıldığını hata analizinde görüyoruz.

## Slayt 8 · Yusuf · 4:35–5:30

Hata analizine bakınca, normal iş gününde GBM ile LSTM neredeyse aynı: yüzde 7,7 ve 7,9. Ama resmi tatil ve arife günlerinde naif taban yüzde 45 hata yapıyor, GBM 21,7, LSTM 19,6. Yani derin modelin değeri takvim olaylarında ortaya çıkıyor. Ablasyonda tatil ve okul özelliklerini çıkarınca Transformer'ın hatası 9,7'den 11,1'e çıkıyor, hava özelliklerini çıkarınca 10,3'e. Sağdaki grafik Marmaray'ın Ramazan Bayramı haftası: kesikli çizgi geçen haftayı kopyalıyor ve bayramı kaçırıyor, yeşil çizgi, yani LSTM, gerçeği izliyor. En kötü günlerimiz 1 Mayıs, yılbaşı ve Kurban Bayramı; eğitimde her bayramdan sadece bir iki örnek var. Demoyu Ahmet Yasin gösterecek.

## Slayt 9 · Ahmet Yasin · 5:30–8:40

[5:30] Teşekkürler Yusuf. Demoyu Gradio ile hazırladık, üç sekmesi var. Tarayıcıya geçiyorum.

[5:50 · Tahmin sekmesi] Hat Marmaray, gün 10 Nisan 2024, yani Ramazan Bayramı; arayüz zaten bu seçimle açılıyor. "Tahmin et"e basıyorum. Siyah çizgi gerçek değer ve modelden gizli. Kesikli çizgi geçen haftanın aynı günü, yani naif taban: bayramı kaçırıyor. Modellerin tahmini gerçeğe daha yakın. Alttaki tabloda her modelin günlük hatası var.

[6:50 · Senaryo sekmesi] Burada "ya şöyle olsaydı?" diye soruyoruz. Hattı M2, günü normal bir iş günü olan 5 Mart Salı yapıyorum; model LSTM. "Bu gün resmi tatil olsun"u işaretleyip çalıştırıyorum: sabahki işe gidiş zirvesi neredeyse yarıya iniyor, günlük toplam yaklaşık yüzde 24 düşüyor. Şimdi tatili kaldırıp yağışı artırıyorum; model yağmurlu günde yolcunun azaldığını da öğrenmiş, ama ablasyonda gördüğümüz gibi tatil bilgisi daha belirleyici.

[8:10 · Dikkat haritası] Son olarak "Göster"e basıyorum: LSTM'in her tahmin saatinde geçmiş 168 saatin hangisine baktığı. Dikkat beklediğimizden dağınık; geçen haftanın değerini modele zaten artık yapısıyla verdiğimiz için onu yeniden aramasına gerek kalmıyor.

## Slayt 10 · Ahmet Yasin · 8:40–9:25

Özetle: dokuz hat ve üç yıllık veriyle LSTM-dikkat ve Transformer kurduk, hatayı mevsimsel tabana göre yüzde 27,9 azalttık. Sınırlılıklarımız da var: hava değerleri gerçekleşen değerler, yani kusursuz hava tahmini varsaydık; bayramdan çok az örnek var; maç, grev, arıza gibi plansız olaylar veride yok; LSTM ile GBM farkı küçük. Sonraki adımda hava tahmin hatasını eklemek ve istasyon düzeyinde graf modelleri denemek istiyoruz. Kod, veri ve rapor GitHub'da. Dinlediğiniz için teşekkür ederiz hocam, sorularınızı alabiliriz.

---

## Demo öncesi prova listesi

- `uv run python app.py` önceden açık, tarayıcıda http://127.0.0.1:7860
- Tahmin: MARMARAY + 2024-04-10 (varsayılan açılış)
- Senaryo: hat M2, gün 2024-03-05 (Salı), model LSTM (varsayılan), "resmi tatil olsun" işaretli → günlük toplam yaklaşık %-24, sabah zirvesi yaklaşık yarıya iner. Sonra tatili kaldırıp yağışı 10 mm yap → yaklaşık %-16. (Marmaray'da tatil senaryosu toplamı %+5 artırır; demoda gösterme, soru gelirse aşağıdaki cevabı kullan)
- Hat seçimi üstte ve tüm sekmeler için ortak: senaryodan sonra hat M2 olarak kalır, dikkat haritası için sorun değil
- Dikkat haritası: dağınık görünür, tek bir odak yoktur; konuşma metni bunu dürüstçe söylüyor

## Olası sorular

- **Neden GBM yerine derin model?** Tatil/arife günlerinde LSTM %19,6, GBM %21,7. Ayrıca çok adımlı çıktı ve dikkat ile yorumlanabilirlik. Normal günlerde fark yok, dürüstçe söyleriz.
- **Neden MAPE değil?** Gece saatlerinde gerçek değer sıfıra yakın, MAPE patlar.
- **Veri sızıntısı var mı?** Bölme kronolojik, hiperparametre ve erken durdurma doğrulama setiyle, test eğitimde hiç görülmedi. Normalizasyon pencerenin kendi geçmişiyle.
- **Hava verisi gerçek değer mi?** Evet, gerçekleşen değerler; kusursuz hava tahmini varsayımı, sınırlılık olarak söylüyoruz.
- **LSTM ile GBM farkı anlamlı mı?** Hayır, genel WAPE'de fark (0,04 puan) LSTM'in tohumlar arası std'sinden (0,20) küçük. RMSE ve günlük toplamda GBM daha iyi. Derin modelin farkı tatil/arifede.
- **Dikkat neden dağınık, "yorumlanabilir" demediniz mi?** Geçen haftanın değeri artık yapısıyla doğrudan veriliyor, dikkatin onu bulması gerekmiyor. Yorumlanabilirlik beklediğimizden sınırlı çıktı; raporda sınırlılık olarak yazdık.
- **Tatil senaryosunda Marmaray neden düşmüyor?** Gerçek veride de öyle: hafta içi tatillerde M2 medyan %-34, Marmaray %+4 (sahil, şehirlerarası, gezi yolculuğu).
- **Doğrulama hatası (%5,5) neden testten (%9,2) düşük?** Doğrulama dönemi (2023'ün 2. yarısı) neredeyse hiç bayram içermiyor; test dönemi yılbaşı, iki bayram ve 1 Mayıs'ı içeriyor.
- **1 Mayıs'ta neden %67 hata?** O gün Valilik kararıyla M2, M7 ve T1'de bazı istasyonlar kapatıldı; veride M2'nin yolcusu %78, T1'in %66 düştü. Bu bilgi modelde yok.
