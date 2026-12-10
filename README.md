# İstanbul Raylı Sistem Saatlik Yolcu Tahmini

**BIL 485 Derin Öğrenme — Dönem Projesi** · İstanbul Medeniyet Üniversitesi, Bilgisayar Mühendisliği

| Ad Soyad | Öğrenci No |
|---|---|
| Hüseyin Melih Özbek | 23120205052 |
| Yusuf Ayık | 23120205021 |
| Ahmet Yasin Geldi | 23120205027 |

İstanbul'daki raylı sistem hatlarının (Marmaray, M1, M2, M4, M5, M7, T1, T4, M3) saatlik turnike geçişlerini, **son 7 günü görerek sonraki 24 saat için** tahmin eden derin öğrenme modelleri. Bir LSTM kodlayıcı-çözücü (Luong (çarpımsal) dikkatli) ve bir Transformer, klasik yöntemlerle karşılaştırılıyor. Modeller tatil, arife, okul tatili ve hava durumu gibi geleceği önceden bilinen bilgileri de kullanıyor.

## Sonuçlar

Test dönemi: 2024-01-01 → 2024-07-25, 9 hat. Ana metrik WAPE (gece saatlerinde gerçek değer ~0 olduğu için MAPE kararsız). Derin modeller 3 tohum ortalaması.

| Model | WAPE | MAE | RMSE |
|---|---|---|---|
| Mevsimsel naif (geçen hafta) | %12,69 | 1.645 | 3.899 |
| Tarihsel ortalama | %12,33 | 1.599 | 3.166 |
| MLP | %9,84 ± 0,08 | 1.275 | 2.723 |
| Transformer | %9,67 ± 0,19 | 1.254 | 2.885 |
| Gradient boosting | %9,19 | 1.191 | 2.353 |
| **LSTM Seq2Seq + dikkat** | **%9,15 ± 0,20** | **1.187** | 2.406 |

- LSTM, mevsimsel naife göre hatayı %27,9 azalttı; GBM ile fark küçük (%9,15 vs %9,19).
- Fark resmi tatil/arife günlerinde açılıyor: naif %45,1, GBM %21,7, LSTM %19,6 (normal iş gününde GBM %7,7, LSTM %7,9).
- Ablasyon (Transformer): tatil/okul özellikleri çıkınca %9,67 → %11,10; hava çıkınca → %10,27.
- En kötü günler: 1 Mayıs, Yılbaşı, Kurban Bayramı. Ayrıntı: `outputs/metrics.json`, `outputs/sekiller/`, `Rapor.docx`.

## Sunum

`sunum/Sunum.pptx` (10 slayt, konuşmacı notlarıyla) ve `sunum/Konusma_Metni.md` (slayt başına konuşma metni, ~5-6 dk + demo).

## Veri

| Kaynak | İçerik | Lisans |
|---|---|---|
| [İBB Açık Veri — Saatlik Toplu Ulaşım Veri Seti](https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set) | 2022-01 → 2024, saat × hat × kart türü bazında geçiş sayısı (ayda 1–1,7 GB CSV) | İBB Açık Veri Lisansı |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | İstanbul saatlik sıcaklık ve yağış | CC BY 4.0 |
| `holidays` paketi + MEB çalışma takvimi | Resmi tatil, arife, okul tatilleri | — |

Ham veri yaklaşık 45 GB olduğu için repoya konmadı. `src/01_indir.py` her ayı indirip hat-saat düzeyinde topluyor. Modellemede kullanılan küçük tablolar (`data/processed/`) repoda bulunuyor, bu yüzden demo ve değerlendirme indirme yapmadan çalışıyor.

**Bölme (kronolojik):** eğitim 2022-01 → 2023-06 · doğrulama 2023-07 → 2023-12 · test 2024-01 → son.

## Modeller

| Model | Açıklama |
|---|---|
| Mevsimsel naif | Geçen haftanın aynı saati |
| Tarihsel ortalama | Eğitim dönemindeki (hat, gün, saat) profili |
| Gradient boosting | HistGradientBoosting, gecikme ve takvim özellikleri |
| MLP | Düzleştirilmiş geçmiş ve özellikler, 2×512 |
| **LSTM Seq2Seq + dikkat** | 2 katmanlı LSTM kodlayıcı-çözücü ve Luong (çarpımsal) dikkat |
| **Transformer** | 168 geçmiş ve 24 gelecek jeton, 3 katmanlı kodlayıcı |

Tüm derin modeller global çalışıyor: tek model tüm hatları öğreniyor ve hat kimliği bir gömme vektörüyle veriliyor. Her pencere kendi geçmiş ortalamasına bölünerek normalize ediliyor (RevIN). Model geçen haftanın aynı saatine eklenecek farkı (artığı) tahmin ediyor. Kayıp fonksiyonu L1, optimizer AdamW ve kosinüs öğrenme oranı. Her model 3 farklı tohumla eğitildi.

## Çalıştırma

```bash
uv sync                      # Python 3.12 ortamı
uv run python app.py         # canlı demo → http://127.0.0.1:7860
./calistir.sh                # baştan sona: indirme → hazırlık → eğitim → değerlendirme → rapor
```

Tek bir modeli eğitmek için: `cd src && uv run python 03_egit.py --model transformer --tohum 0`

## Demo

`app.py` (Gradio) üç sekmeden oluşuyor:
1. **Tahmin:** Hat ve test dönemi günü seçilir. Modellerin 24 saatlik tahmini gerçek değer ve geçen hafta tabanıyla birlikte çizilir.
2. **Senaryo:** Aynı gün tatil olsaydı, yağmur yağsaydı ya da sıcaklık farklı olsaydı modelin tahmini nasıl değişirdi?
3. **Dikkat haritası:** LSTM'in her tahmin saati için geçmiş haftanın hangi saatlerine baktığını gösterir.

## Dosya yapısı

```
src/
  01_indir.py          İBB verisini aylık indirip hat-saat bazında toplar
  02_hazirla.py        hat seçimi, eksik gün işaretleme, takvim ve hava özellikleri
  02b_veri_analizi.py  keşifsel veri analizi ve grafikler
  takvim.py            resmi tatil, arife, okul tatili
  veri.py              pencereleme ve PyTorch Dataset
  modeller.py          MLP, LSTM Seq2Seq + dikkat, Transformer
  03_egit.py           eğitim (erken durdurma, tohum, ablasyon seçenekleri)
  04_tabanlar.py       mevsimsel naif, tarihsel ortalama, gradient boosting
  05_degerlendir.py    metrikler, hata analizi, grafikler → outputs/
  06_rapor.py          Rapor.docx
app.py                 Gradio demo
outputs/               metrics.json, eda.json, sekiller/, modeller/ (eğitilmiş ağırlıklar)
```
