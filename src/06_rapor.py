"""Teknik raporu (Rapor.docx) outputs/metrics.json ve outputs/eda.json'dan üretir."""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

KOK = Path(__file__).resolve().parents[1]
M = json.loads((KOK / "outputs/metrics.json").read_text())
E = json.loads((KOK / "outputs/eda.json").read_text())
SEK = KOK / "outputs/sekiller"
UYELER = json.loads((KOK / "ekip.json").read_text()) if (KOK / "ekip.json").exists() else []

AD = {"mevsimsel_naif": "Mevsimsel naif (geçen hafta)", "tarihsel_ort": "Tarihsel ortalama profil",
      "gbm": "Gradient boosting (HistGBM)", "mlp": "MLP", "lstm": "LSTM Seq2Seq + Luong dikkat",
      "transformer": "Transformer (kodlayıcı)", "transformer_havasiz": "Transformer — hava özellikleri yok",
      "transformer_tatilsiz": "Transformer — tatil/okul özellikleri yok"}
ANA = [k for k in ["mevsimsel_naif", "tarihsel_ort", "gbm", "mlp", "lstm", "transformer"] if k in M["genel"]]
ABL = [k for k in ["transformer", "transformer_havasiz", "transformer_tatilsiz"] if k in M["genel"]]


def yuzde(x, n=1):
    return f"%{100 * x:.{n}f}".replace(".", ",")


def ondalik(x, n):
    return f"{x:.{n}f}".replace(".", ",")


def sayi(x):
    return f"{x:,.0f}".replace(",", ".")


def pm(d, k="WAPE"):
    o, s = d[k]["ort"], d[k]["std"]
    if k == "WAPE":
        return yuzde(o, 2) + (f" ± {100 * s:.2f}".replace(".", ",") if d[k]["n_tohum"] > 1 else "")
    return sayi(o) + (f" ± {sayi(s)}" if d[k]["n_tohum"] > 1 else "")


def tablo(doc, basliklar, satirlar, genislik=None):
    t = doc.add_table(rows=1, cols=len(basliklar))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, b in enumerate(basliklar):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(b); r.bold = True; r.font.size = Pt(9.5)
    for s in satirlar:
        cells = t.add_row().cells
        for i, v in enumerate(s):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(9.5)
    if genislik:
        for row in t.rows:
            for i, w in enumerate(genislik):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def sekil(doc, dosya, aciklama, gen=15.5):
    if not (SEK / dosya).exists():
        return
    doc.add_picture(str(SEK / dosya), width=Cm(gen))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(aciklama); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        r.italic = True; r.font.size = Pt(9.5)


def main():
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2)

    g = M["genel"]; en = M["en_iyi_model"]
    naif = g["mevsimsel_naif"]["WAPE"]["ort"]; gbm = g.get("gbm", {}).get("WAPE", {}).get("ort")
    eniyi_w = g[en]["WAPE"]["ort"]
    sg = M["segment"]; TAT, NOR = "Resmi tatil / arife", "Normal iş günü"
    tat_kat = sg[en][TAT]["ort"] / sg[en][NOR]["ort"]

    # ---------- Kapak ----------
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("BIL 485 DERİN ÖĞRENME — DÖNEM PROJESİ TEKNİK RAPORU"); r.bold = True; r.font.size = Pt(12)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("İstanbul Raylı Sistemlerinde Saatlik Yolcu Talebinin\nDerin Öğrenme ile 24 Saat Önceden Tahmini")
    r.bold = True; r.font.size = Pt(18); r.font.color.rgb = RGBColor(0x26, 0x46, 0x53)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("LSTM kodlayıcı-çözücü (dikkat mekanizmalı) ve Transformer mimarilerinin klasik yöntemlerle karşılaştırılması").italic = True
    doc.add_paragraph()
    if UYELER:
        tablo(doc, ["Ad Soyad", "Öğrenci No"], [[u["ad"], u["no"]] for u in UYELER], [8, 5])
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("İstanbul Medeniyet Üniversitesi — Bilgisayar Mühendisliği\nAralık 2026")

    # ---------- Özet ----------
    doc.add_heading("Özet", level=1)
    doc.add_paragraph(
        f"Bu çalışmada İstanbul Büyükşehir Belediyesi Açık Veri Portalı'nın saatlik toplu ulaşım verisinden "
        f"{E['hat_sayisi']} raylı hattın ({', '.join(E['hatlar'])}) saatlik turnike geçiş serileri çıkarılmış; "
        f"son 7 günü (168 saat) gören bir modelle sonraki 24 saatin yolcu talebi tahmin edilmiştir. "
        f"Takvim (resmi tatil, arife, okul tatili) ve hava durumu (sıcaklık, yağış) gelecek için bilinen değişkenler olarak eklenmiştir. "
        f"Üç derin mimari (MLP, dikkat mekanizmalı LSTM kodlayıcı-çözücü, Transformer kodlayıcı) üç klasik tabana "
        f"(mevsimsel naif, tarihsel ortalama, gradient boosting) karşı, kronolojik olarak ayrılmış ve eğitimde hiç görülmemiş "
        f"{M['test_donemi'][0][:10]} – {M['test_donemi'][1][:10]} test döneminde değerlendirilmiştir. "
        f"En iyi model ({AD[en]}) test WAPE değerini {yuzde(eniyi_w, 2)} ile mevsimsel naif tabana ({yuzde(naif, 2)}) göre "
        f"{yuzde((naif - eniyi_w) / naif)} düşürmüştür"
        + (f"; gradient boosting tabanı {yuzde(gbm, 2)} olmuştur." if gbm else ".")
        + f" Gradient boosting ile en iyi derin model arasındaki fark tohumlar arası değişim düzeyindedir; derin modelin üstünlüğü "
          f"resmi tatil ve arife saatlerinde ortaya çıkmaktadır ({AD[en]}: {yuzde(sg[en][TAT]['ort'])}, gradient boosting: "
          f"{yuzde(sg['gbm'][TAT]['ort'])}). Bu saatlerde hata, normal iş gününe göre yaklaşık {ondalik(tat_kat, 1)}"
        + " kat yüksektir. "
          "Eğitilen modeller, senaryo analizi ve dikkat görselleştirmesi içeren bir Gradio arayüzüyle canlı olarak sunulmaktadır.")

    # ---------- 1. Problem ----------
    doc.add_heading("1. Problem Tanımı ve Önemi", level=1)
    doc.add_paragraph(
        "İstanbul raylı sistemleri günde milyonlarca yolculuk taşır ve sefer sıklığı, vagon sayısı, personel ve istasyon "
        "güvenliği gibi operasyonel kararlar saatlik talebe göre planlanır. Talebin önceden bilinmesi, zirve saatlerde aşırı "
        "kalabalığı azaltmak, boş seferleri ve enerji tüketimini düşürmek için gereklidir. Kısa vadeli yolcu akışı tahmini "
        "akıllı ulaşım sistemlerinin temel problemlerinden biridir (Liu vd., 2019; Zhang vd., 2021).")
    doc.add_paragraph(
        "Görev: her hat için, gün başında (veya herhangi bir saatte) geçmiş 168 saatlik geçiş serisine ve gelecek 24 saatin "
        "takvim/hava bilgisine bakarak sonraki 24 saatin her biri için geçiş sayısını tahmin etmek (çok adımlı, çok değişkenli "
        "zaman serisi regresyonu). Hedef çıktı 24 boyutlu bir vektördür.")
    doc.add_paragraph(
        f"Veride belirgin örüntüler vardır: iş günlerinde sabah ve akşam olmak üzere iki zirve bulunur (en yoğun saat "
        f"{E['zirve_saat_is_gunu']}:00); cumartesi talebi iş gününe göre {yuzde(E['cumartesi_etkisi'])}, pazar "
        f"{yuzde(E['pazar_etkisi'])}, resmi tatiller ise {yuzde(E['tatil_etkisi'])} farklıdır. Bu örüntüler basit "
        "yöntemlerle kısmen yakalanabilir; zorluk, bayram/arife gibi seyrek olaylarda, hava koşullarında ve hatlar arası "
        "farklılıklarda ortaya çıkar.")

    # ---------- 2. Veri ----------
    doc.add_heading("2. Veri Seti", level=1)
    doc.add_paragraph(
        "Kaynak: İBB Açık Veri Portalı, “Saatlik Toplu Ulaşım Veri Seti” (hourly-public-transport-data-set, İBB Açık Veri "
        "Lisansı). Her ay için ayrı bir CSV dosyası (ayda 1–1,7 GB, on milyonlarca satır) vardır; her satır bir tarih-saat, "
        "ulaşım türü, hat, aktarma türü, kart türü ve ilçe kırılımında geçiş (number_of_passage) ve tekil yolcu "
        "(number_of_passenger) sayısı içerir. Hava durumu verisi Open-Meteo tarihsel arşivinden (ERA5 tabanlı, saatlik, "
        "İstanbul merkez) alınmıştır. Resmi tatiller `holidays` kütüphanesinden, okul tatilleri MEB çalışma takviminden "
        "kodlanmıştır.")
    tablo(doc, ["Özellik", "Değer"], [
        ["Dönem", f"{E['donem'][0][:10]} – {E['donem'][1][:10]} ({sayi(E['saat'])} saat)"],
        ["Ham veri", "Aylık CSV'ler, toplam ~45 GB; hat-saat düzeyinde toplanarak ~70 MB'a indirildi"],
        ["Seçilen hatlar", f"{E['hat_sayisi']}: " + ", ".join(E["hatlar"])],
        ["Toplam geçiş", f"{sayi(E['toplam_gecis'])}"],
        ["Günlük ortalama (seçilen hatlar)", sayi(E["gunluk_ortalama_sistem"])],
        ["Veri boşluğu olan gün", f"{E['bos_gun_sayisi']}"],
        ["Girdi / çıktı", f"{E['L']} saat geçmiş → {E['H']} saat tahmin"],
        ["Bilinen gelecek değişkenleri", ", ".join(E["ozellikler"])],
        ["Örnek sayısı (hat × başlangıç saati)", f"eğitim {sayi(E['ornek_sayisi']['egitim'])}, doğrulama {sayi(E['ornek_sayisi']['dogrulama'])}, test {sayi(E['ornek_sayisi']['test'])}"],
    ], [5, 11])
    doc.add_heading("2.1 Ön işleme", level=2)
    for m in [
        "Ham CSV'ler 3 milyon satırlık parçalar halinde okunup (tarih, saat, hat) bazında toplandı; yalnızca raylı sistem (RAYLI) satırları kullanıldı.",
        f"Hat seçimi: tüm dönem boyunca verisi bulunan (gün kapsaması ≥ %97) ve günlük ortalaması ≥ 20.000 geçiş olan hatlar alındı. "
        f"Dönem içinde açılan (ör. M8, M11) veya çok düşük hacimli hatlar (füniküler, teleferik, nostaljik tramvay) elendi.",
        "Eksik saatler: hattın çalıştığı bir günde kaydı olmayan saat (gece) 0 kabul edildi; sistemin tamamında kaydın olmadığı veya toplam geçişin medyanın %30'unun altına düştüğü günler veri boşluğu sayılıp NaN bırakıldı. NaN içeren pencereler eğitim ve testten çıkarıldı.",
        "Seviye normalizasyonu: her pencere, kendi geçmiş 168 saatinin ortalamasına bölündü (RevIN; Kim vd., 2022). Böylece hatlar arası ölçek farkı ve yıllar içindeki talep artışı modelden ayrıştırıldı; tahmin aynı katsayıyla geri ölçeklendi.",
        "Özellikler: saat ve haftanın günü (sin/cos), cumartesi/pazar, resmi tatil, arife (13:00 sonrası), okul tatili, yılın günü (sin/cos), standartlaştırılmış sıcaklık ve log(1+yağış).",
        "Bölme kronolojiktir (zaman serisinde rastgele bölme gelecek bilgisini sızdırır): eğitim 2022-01 – 2023-06, doğrulama 2023-07 – 2023-12, test 2024-01 ve sonrası. Erken durdurma ve hiperparametre seçimi yalnız doğrulama setiyle yapıldı.",
    ]:
        doc.add_paragraph(m, style="List Bullet")
    sekil(doc, "eda_gunluk_seri.png", "Şekil 1. Seçilen hatların günlük toplam geçişi ve eğitim/doğrulama/test bölmeleri.")
    sekil(doc, "eda_saatlik_profil.png", "Şekil 2. İş günü, cumartesi ve pazar için ortalama saatlik profil.", 11)
    sekil(doc, "eda_hatlar.png", "Şekil 3. Hatlara göre günlük ortalama geçiş.", 11)

    # ---------- 3. Literatür ----------
    doc.add_heading("3. İlgili Çalışmalar", level=1)
    tablo(doc, ["Yaklaşım", "Örnek çalışmalar", "Güçlü yön", "Zayıf yön"], [
        ["İstatistiksel (ARIMA/SARIMA, üstel düzeltme)", "Williams & Hoel (2003)", "Yorumlanabilir, az veri ister", "Doğrusal; tatil ve dış değişkenleri sınırlı ele alır; her seri ayrı model"],
        ["Klasik ML (ağaç topluluğu, SVR)", "Gradient boosting tabanları (Friedman, 2001)", "Tablo özelliklerinde güçlü, hızlı", "Zamansal bağımlılık elle özellik mühendisliği ister"],
        ["RNN / LSTM", "Ma vd. (2015); Liu vd. (2019) DeepPF", "Ardışık bağımlılığı öğrenir", "Uzun dizilerde yavaş, bilgi darboğazı"],
        ["Kodlayıcı-çözücü + dikkat", "Sutskever vd. (2014); Bahdanau vd. (2015); Luong vd. (2015)", "Çok adımlı çıktı, hangi geçmişe bakıldığı görülebilir", "Hâlâ ardışık hesap"],
        ["Transformer tabanlı", "Vaswani vd. (2017); Lim vd. (2021) TFT; Zhou vd. (2021) Informer; Nie vd. (2023) PatchTST", "Uzun bağlam, paralel eğitim, bilinen gelecek girdileri", "Çok veri ister; basit doğrusal modellere karşı üstünlüğü tartışmalı (Zeng vd., 2023)"],
        ["Graf tabanlı uzamsal-zamansal", "Li vd. (2018) DCRNN; Yu vd. (2018) STGCN", "İstasyonlar arası ilişkiyi kullanır", "Ağ yapısı/istasyon düzeyi veri gerektirir"],
    ], [3.4, 4.2, 4, 4.4])
    doc.add_paragraph(
        "Literatürden çıkan iki önemli ders bu projenin tasarımını belirledi: (1) güçlü mevsimsel yapıya sahip serilerde basit "
        "tabanlar (geçen haftanın aynı saati) çok rekabetçidir, bu yüzden derin modellerin bu tabana göre kazancı açıkça "
        "raporlanmalıdır (Zeng vd., 2023); (2) tatil ve hava gibi geleceği bilinen değişkenler tahmine doğrudan verilmelidir (Lim vd., 2021).")

    # ---------- 4. Yöntem ----------
    doc.add_heading("4. Önerilen Çözüm", level=1)
    doc.add_paragraph(
        "Tüm hatlar için tek bir global model eğitildi; hat kimliği öğrenilebilir bir gömme (embedding) vektörüyle verildi. "
        "Tüm derin modeller artık (residual) biçimde tahmin yapar: çıktı = geçen haftanın aynı saati + modelin öğrendiği "
        "düzeltme. Böylece model örüntüyü sıfırdan öğrenmek yerine haftalık tekrardan sapmaları (tatil, hava, eğilim) öğrenir.")
    tablo(doc, ["Model", "Yapı", "Seçim gerekçesi"], [
        ["MLP", "Geçmiş 168 değer + tüm özellikler düzleştirilir → 2×512 GELU + dropout → 24 çıktı", "Ardışıklık varsayımı olmayan derin taban"],
        ["LSTM Seq2Seq + dikkat", "2 katmanlı LSTM kodlayıcı (128) geçmişi okur; 2 katmanlı LSTM çözücü 24 gelecek saatin bilinen özelliklerini okur; Luong (çarpımsal) dikkat her gelecek saat için geçmiş 168 saate ağırlık verir", "Zaman serisinin ardışık yapısına uygun; dikkat ağırlıkları yorumlanabilir; çözücü otoregresif olmadığı için hata birikmez"],
        ["Transformer", "192 jeton (168 geçmiş + 24 gelecek); jeton = [değer, gelecek bayrağı, özellikler] → 96 boyut + öğrenilebilir konum + hat gömmesi; 3 kodlayıcı katmanı, 4 başlık, pre-LN; gelecek jetonlarının çıktısı tahmin", "Uzak geçmişe (ör. 1 hafta önce aynı saat) doğrudan erişim, paralel eğitim, bilinen gelecek girdilerini doğal biçimde kullanma"],
    ], [3.2, 7.6, 5.2])
    tr_ = {k: v for k, v in M["egitim"].items() if v["tohum"] == 0 and not v["ozellik_yok"]}
    tablo(doc, ["Hiperparametre", "Değer"], [
        ["Kayıp fonksiyonu", "L1 (ortalama mutlak hata), normalize ölçekte — aykırı değerlere (bayram) MSE'den daha dayanıklı ve WAPE metriğiyle uyumlu"],
        ["Optimizasyon", "AdamW (ağırlık azaltma 1e-4), 300 adım ısınma + kosinüs öğrenme oranı azaltma, gradyan kırpma 1,0"],
        ["Öğrenme oranı", ", ".join(f"{k}: {v['lr']:g}" for k, v in sorted(tr_.items()))],
        ["Batch / epok", "256 / en fazla 15, doğrulama WAPE'si 4 epok iyileşmezse erken durdurma"],
        ["Parametre sayısı", ", ".join(f"{v['model']}: {sayi(v['parametre'])}" for k, v in sorted(tr_.items()))],
        ["Tekrar", "Her derin model 3 farklı tohumla (0, 1, 2) eğitildi; sonuçlar ortalama ± standart sapma"],
        ["Donanım", "Apple M4 (MPS), 16 GB bellek"],
    ], [4, 12])
    sekil(doc, "kayip_egrileri.png", "Şekil 4. Eğitim ve doğrulama kayıp eğrileri (tohum 0).")

    # ---------- 5. Sonuçlar ----------
    doc.add_heading("5. Sonuçlar", level=1)
    doc.add_paragraph(
        "Metrikler: MAE (saatlik ortalama mutlak hata, geçiş), RMSE ve WAPE = Σ|tahmin − gerçek| / Σ gerçek. "
        "Gece saatlerinde gerçek değer sıfıra yakın olduğu için MAPE tanımsız/kararsızdır; bu nedenle ana metrik WAPE'dir.")
    tablo(doc, ["Model", "WAPE", "MAE", "RMSE", "Günlük toplam WAPE"], [
        [AD[k], pm(g[k]), pm(g[k], "MAE"), pm(g[k], "RMSE"), yuzde(M["gunluk_toplam_wape"][k]["ort"], 2)] for k in ANA
    ], [5.2, 3, 2.6, 2.6, 2.6])
    sirali = sorted(ANA, key=lambda k: g[k]["WAPE"]["ort"])
    std_en = g[en]["WAPE"]["std"]
    gt = M["gunluk_toplam_wape"]; gt_en = min(ANA, key=lambda k: gt[k]["ort"])
    dog = {}
    for v in M["egitim"].values():
        if not v["ozellik_yok"]:
            dog.setdefault(v["model"], []).append(v["en_iyi_dogrulama_wape"])
    doc.add_paragraph(
        f"Tüm öğrenen modeller (gradient boosting dahil) iki basit tabanı açık farkla geçmiştir: mevsimsel naif {yuzde(naif, 2)}, "
        f"tarihsel ortalama {yuzde(g['tarihsel_ort']['WAPE']['ort'], 2)} iken öğrenen modeller %9–10 aralığındadır. En düşük saatlik "
        f"WAPE {AD[en]} modelindedir ({yuzde(eniyi_w, 2)}). Ancak gradient boosting ({yuzde(gbm, 2)}) ile arasındaki "
        f"{ondalik(100 * (gbm - eniyi_w), 2)} puanlık fark, LSTM'in tohumlar arası standart sapmasından "
        f"({ondalik(100 * std_en, 2)} puan) küçüktür; bu nedenle genel metrikte iki model istatistiksel olarak "
        "ayrışmamaktadır. Gradient boosting'in bu kadar güçlü olması, verideki örüntünün büyük ölçüde haftalık tekrar ve takvimle "
        "açıklanabildiğini göstermektedir; bu, literatürdeki “basit tabanlar çok güçlüdür” bulgusuyla (Zeng vd., 2023) uyumludur.")
    doc.add_paragraph(
        f"Transformer ({yuzde(g['transformer']['WAPE']['ort'], 2)}), daha az parametreye rağmen LSTM'in gerisinde kalmıştır. "
        "Olası nedenler: seri başına yalnızca ~1,5 yıllık eğitim verisi olması (Transformer'lar genellikle daha fazla veri ister) ve "
        "artık tahmin yapısının geçen haftanın değerini zaten doğrudan vermesi, yani Transformer'ın uzak geçmişe erişim avantajının "
        "bu problemde daha az belirleyici olmasıdır. RMSE'de gradient boosting en iyidir; RMSE büyük hataları daha çok cezalandırdığı için "
        f"bu, derin modellerin ortalamada daha isabetli olsa da bazı saatlerde daha büyük tekil hatalar yaptığını gösterir. Günlük toplam yolcu sayısında ise en düşük hata {AD[gt_en]} "
        f"modelindedir ({yuzde(gt[gt_en]['ort'], 2)}; {AD[en]}: {yuzde(gt[en]['ort'], 2)}): LSTM saatlik profili daha iyi izlerken "
        "günlük seviyeyi daha az isabetli tutturmaktadır.")
    doc.add_paragraph(
        f"Doğrulama ve test hataları arasında belirgin bir fark vardır (LSTM doğrulama WAPE ortalaması "
        f"{yuzde(sum(dog['lstm']) / len(dog['lstm']), 2)}, test {yuzde(g['lstm']['WAPE']['ort'], 2)}). Doğrulama dönemi olan "
        "2023'ün ikinci yarısında dini bayram neredeyse yoktur; test dönemi ise yılbaşı, Ramazan ve Kurban Bayramları ile 1 Mayıs'ı "
        "içerir. Tahmin ufkuna göre hata ise neredeyse sabittir (Şekil 6): çözücü otoregresif olmadığı ve gelecek saatlerin takvim "
        "bilgisi doğrudan verildiği için 24. saatin tahmini 1. saatinkinden belirgin biçimde kötü değildir.")
    sekil(doc, "model_karsilastirma.png", "Şekil 5. Test döneminde modellerin WAPE değerleri (hata çubukları: 3 tohum std).", 13)
    sekil(doc, "ufuk_hatasi.png", "Şekil 6. Tahmin ufkuna göre hata.", 13)
    sekil(doc, "hat_hatasi.png", "Şekil 7. Hat bazında hata.", 13)

    doc.add_heading("5.1 Hata analizi", level=2)
    seg = list(next(iter(M["segment"].values())).keys())
    tablo(doc, ["Model"] + seg, [[AD[k]] + [yuzde(M["segment"][k][s]["ort"]) for s in seg] for k in ANA])
    sekil(doc, "segment_hatasi.png", "Şekil 8. Duruma göre WAPE.")
    import datetime as dt
    kotu = M["en_kotu_gunler"]; n_tat = sum(1 for d in kotu if d["tatil"])
    tatil_gunleri = {d["tarih"] for d in kotu if d["tatil"] and d["tatil"] != "arife"}
    hafta_sonra = [d["tarih"] for d in kotu if not d["tatil"]
                   and str(dt.date.fromisoformat(d["tarih"]) - dt.timedelta(days=7)) in tatil_gunleri]
    doc.add_paragraph(f"{AD[en]} için günlük WAPE'nin en yüksek olduğu 10 test günü:")
    tablo(doc, ["Tarih", "Gün", "WAPE", "Takvim olayı"],
          [[d["tarih"], d["gun"], yuzde(d["wape"]), d["tatil"] or "—"] for d in M["en_kotu_gunler"]], [3, 2, 2.5, 7])
    doc.add_paragraph(
        f"Hata analizi, derin modellerin katkısının nerede olduğunu gösterir. Normal iş günlerinde gradient boosting "
        f"({yuzde(sg['gbm'][NOR]['ort'])}) ile {AD[en]} ({yuzde(sg[en][NOR]['ort'])}) pratikte aynıdır. Resmi tatil ve arife "
        f"saatlerinde ise mevsimsel naif taban {yuzde(sg['mevsimsel_naif'][TAT]['ort'])} hata yapar, çünkü geçen haftanın normal "
        f"gününü kopyalar; gradient boosting {yuzde(sg['gbm'][TAT]['ort'])}, LSTM {yuzde(sg[en][TAT]['ort'])}, Transformer "
        f"{yuzde(sg['transformer'][TAT]['ort'])} hataya iner. Bu saatler test saatlerinin yalnızca ~%7'sidir, ancak hata burada "
        f"normal iş gününün yaklaşık {ondalik(tat_kat, 1)} katıdır."
        f" En kötü {len(kotu)} günün {n_tat} tanesi resmi tatil "
        f"veya arifedir." + (f" {' ve '.join(hafta_sonra)} ise bir hafta önce tatil olan günlerdir: artık yapısında başlangıç noktası "
        "olarak kullanılan “geçen haftanın aynı saati” bu kez bir tatil gününe denk gelir ve model bu düşük değeri yeterince "
        "düzeltememektedir. Bu, artık tasarımının bilinen bir zayıf noktasıdır." if hafta_sonra else "")
        + " 1 Mayıs'taki çok yüksek hata ayrıca dikkat çekicidir: veride o gün M2'nin günlük yolcusu bir önceki haftaya göre %78, "
        "T1'inki %66 düşmüştür; önceki yıllarda 1 Mayıs'taki düşüş çok daha küçüktür. O gün Valilik kararıyla M2, M7 ve T1 "
        "hatlarında bazı istasyonlar kapatılmış, Taksim-Kabataş füniküleri durdurulmuştur; bu bilgi modelin girdilerinde yoktur.")
    sekil(doc, "ornek_normal_hafta.png", "Şekil 9. Normal bir haftada günlük 24 saatlik tahminler.")
    sekil(doc, "ornek_bayram_haftasi.png", "Şekil 10. Ramazan Bayramı haftasında tahminler: geçen haftayı kopyalayan taban bayramı kaçırır.")
    if len(ABL) > 1:
        doc.add_heading("5.2 Ablasyon: dış değişkenlerin katkısı", level=2)
        tablo(doc, ["Model", "WAPE (tümü)", "Resmi tatil / arife", "Yağışlı saat"],
              [[AD[k], yuzde(g[k]["WAPE"]["ort"], 2), yuzde(M["segment"][k]["Resmi tatil / arife"]["ort"]), yuzde(M["segment"][k]["Yağışlı saat (>1 mm)"]["ort"])] for k in ABL])
        if {"transformer_havasiz", "transformer_tatilsiz"} <= set(ABL):
            YAG = "Yağışlı saat (>1 mm)"
            doc.add_paragraph(
                f"Tatil ve okul özellikleri çıkarıldığında genel WAPE {yuzde(g['transformer']['WAPE']['ort'], 2)} → "
                f"{yuzde(g['transformer_tatilsiz']['WAPE']['ort'], 2)} yükselir; artışın neredeyse tamamı tatil/arife saatlerindendir "
                f"({yuzde(sg['transformer'][TAT]['ort'])} → {yuzde(sg['transformer_tatilsiz'][TAT]['ort'])}). Hava özellikleri "
                f"çıkarıldığında genel WAPE {yuzde(g['transformer_havasiz']['WAPE']['ort'], 2)} olur ve en çok yağışlı saatler "
                f"etkilenir ({yuzde(sg['transformer'][YAG]['ort'])} → {yuzde(sg['transformer_havasiz'][YAG]['ort'])}). Yani her iki "
                "dış değişken grubu da beklenen yerde katkı sağlamaktadır; takvim bilgisi daha belirleyicidir. Ablasyonlar tek tohumla "
                "yapılmıştır, bu nedenle küçük farklar dikkatli yorumlanmalıdır.")

    # ---------- 6. Demo ----------
    doc.add_heading("6. Demo / Uygulama", level=1)
    doc.add_paragraph(
        "Eğitilen modeller `app.py` ile başlatılan bir Gradio web arayüzünde sunulur (uv run python app.py → http://127.0.0.1:7860). "
        "Arayüzde üç sekme vardır: (1) Tahmin — hat ve test dönemindeki bir gün seçilir, modellerin 24 saatlik tahmini gerçek değer ve "
        "geçen hafta tabanıyla birlikte çizilir, günlük toplam ve WAPE tablo halinde verilir; (2) Senaryo — aynı gün için resmi tatil, "
        "yağış ve sıcaklık değiştirilerek modelin tepkisi gözlenir; (3) Dikkat haritası — LSTM'in her tahmin saati için geçmiş haftanın "
        "hangi saatlerine ağırlık verdiği gösterilir.")
    doc.add_paragraph(
        "Senaryo sekmesinde modele “bu gün resmi tatil olsun” denildiğinde tüm hatlarda sabah zirvesi belirgin biçimde düşer. Günlük "
        "toplamın yönü ise hatta göre değişir: işe gidiş ağırlıklı M2'de toplam düşerken Marmaray'da hafif artar. Bu, gerçek veriyle "
        "tutarlıdır: veride hafta içine denk gelen resmi tatillerde M2'nin günlük yolcusu bir önceki haftaya göre medyan %34 azalırken, "
        "sahil ve şehirlerarası bağlantıları olan Marmaray'da medyan %4 artmaktadır.")
    doc.add_paragraph(
        "Dikkat haritaları beklenenden daha dağınıktır: test döneminde LSTM'in dikkati tek bir saate odaklanmaz ve bir hafta önceki aynı "
        "saate verilen ağırlık eşit dağılıma yakındır. Bunun olası nedeni, geçen haftanın aynı saatinin modele artık yapısı üzerinden "
        "zaten doğrudan verilmesidir; dikkat mekanizmasının bu bilgiyi yeniden bulması gerekmez. Bu nedenle dikkat ağırlıkları modelin "
        "davranışı hakkında sınırlı bir açıklama sunar ve kesin bir yorum için kullanılmamalıdır.")

    # ---------- 7. Sonuç ----------
    doc.add_heading("7. Sonuç ve Sınırlılıklar", level=1)
    doc.add_paragraph(
        f"Derin modeller güçlü bir mevsimsel tabana karşı anlamlı iyileşme sağlamıştır ({AD[en]}: {yuzde(eniyi_w, 2)} vs. "
        f"{yuzde(naif, 2)}, {yuzde((naif - eniyi_w) / naif)} azalma). Ancak iyi kurulmuş bir gradient "
        f"boosting modeli ({yuzde(gbm, 2)}) genel metrikte aynı düzeydedir ve RMSE ile günlük toplam hatasında daha iyidir. Derin "
        f"modelin açık üstünlüğü resmi tatil ve arife saatlerindedir ({yuzde(sg[en][TAT]['ort'])} vs. {yuzde(sg['gbm'][TAT]['ort'])}); "
        "ayrıca tek bir global model 24 saatlik çıktıyı birlikte üretir ve senaryo analizine doğal olarak izin verir. Bu sonuç, "
        "derin öğrenmenin bu problemde her durumda daha iyi olmadığını, kazancın seyrek ve düzensiz takvim olaylarında yoğunlaştığını "
        "göstermektedir. Sınırlılıklar ve sonraki adımlar:")
    for m in [
        "Hava değişkenleri test döneminde gerçekleşen değerlerdir (kusursuz hava tahmini varsayımı); gerçek kullanımda hava tahmini hatası eklenir.",
        "Bayram gibi olaylar yılda birkaç kez görülür; eğitim döneminde her bayram türünden yalnızca 1–2 örnek vardır. Daha uzun geçmiş veya olay özelinde özellikler (bayram günü sırası, köprü günleri) hatayı azaltabilir.",
        "Maç, konser, arıza ve grev gibi plansız olaylar veri setinde yoktur ve en kötü günlerin bir kısmını açıklar.",
        "Hat düzeyinde tahmin yapılmıştır; istasyon düzeyi veri ve graf tabanlı modeller (DCRNN, STGCN) sonraki adım olabilir.",
        "Dikkat ağırlıkları dağınık olduğu için modelin yorumlanabilirliği sınırlıdır; artık yapısı olmadan eğitilen bir modelle karşılaştırma bu konuyu netleştirebilir.",
        "Ablasyon deneyleri tek tohumla yapılmıştır; daha fazla tohumla tekrarlanması sonuçları güçlendirir.",
    ]:
        doc.add_paragraph(m, style="List Bullet")

    # ---------- Kaynakça ----------
    doc.add_heading("Kaynakça", level=1)
    for k in [
        "Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR.",
        "Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. EMNLP.",
        "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.",
        "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.",
        "İBB Açık Veri Portalı. Saatlik Toplu Ulaşım Veri Seti. https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set",
        "Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., & Choo, J. (2022). Reversible instance normalization for accurate time-series forecasting against distribution shift. ICLR.",
        "Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. ICLR.",
        "Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal fusion transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting, 37(4), 1748–1764.",
        "Liu, Y., Liu, Z., & Jia, R. (2019). DeepPF: A deep learning based architecture for metro passenger flow prediction. Transportation Research Part C, 101, 18–34.",
        "Ma, X., Tao, Z., Wang, Y., Yu, H., & Wang, Y. (2015). Long short-term memory neural network for traffic speed prediction using remote microwave sensor data. Transportation Research Part C, 54, 187–197.",
        "Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with transformers. ICLR.",
        "Open-Meteo. Historical Weather API. https://open-meteo.com/en/docs/historical-weather-api",
        "Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. NeurIPS.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. NeurIPS.",
        "Williams, B. M., & Hoel, L. A. (2003). Modeling and forecasting vehicular traffic flow as a seasonal ARIMA process. Journal of Transportation Engineering, 129(6), 664–672.",
        "Yu, B., Yin, H., & Zhu, Z. (2018). Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting. IJCAI.",
        "Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are transformers effective for time series forecasting? AAAI.",
        "Zhang, J., Chen, F., Cui, Z., Guo, Y., & Zhu, Y. (2021). Deep learning architecture for short-term passenger flow forecasting in urban rail transit. IEEE Transactions on Intelligent Transportation Systems, 22(11), 7004–7014.",
        "Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). Informer: Beyond efficient transformer for long sequence time-series forecasting. AAAI.",
    ]:
        doc.add_paragraph(k, style="List Number")

    doc.save(KOK / "Rapor.docx")
    print("Rapor.docx yazıldı")


if __name__ == "__main__":
    main()
