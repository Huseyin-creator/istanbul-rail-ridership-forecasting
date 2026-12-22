"""Canlı demo: İstanbul raylı sistem saatlik yolcu tahmini.

Çalıştırma:  uv run python app.py   ->  http://127.0.0.1:7860
"""
import base64
from html import escape
from io import BytesIO
from itertools import count
import json
import os
import sys
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))
from modeller import MODELLER  # noqa: E402
from veri import BOLMELER, H, L, yukle  # noqa: E402

AD = {"transformer": "Transformer", "lstm": "LSTM Seq2Seq + dikkat", "mlp": "MLP"}
RENK = {"gercek": "#FFFFFF", "naif": "#8FA5B5", "lstm": "#45CDBB", "transformer": "#FF9B82", "mlp": "#7EA6FF"}

V = yukle()
OZ = {a: i for i, a in enumerate(V.ozellik_adlari)}
MODEL = {}
for k in AD:
    p = KOK / "outputs/modeller" / f"{k}_s0.pt"
    if p.exists():
        m = MODELLER[k](len(V.hatlar), V.x.shape[1])
        m.load_state_dict(torch.load(p, map_location="cpu"))
        MODEL[k] = m.eval()

test_bas = V.zaman.get_loc(pd.Timestamp(BOLMELER["test"][0]))
GUNLER = [str(d.date()) for d in pd.date_range(V.zaman[test_bas], V.zaman[-H], freq="D")
          if not np.isnan(V.y[V.zaman.get_loc(d) - L:V.zaman.get_loc(d) + H]).any()]


def girdi(hat_i, t, x=None):
    x = V.x if x is None else x
    y = np.nan_to_num(V.y[:, hat_i])
    gec = torch.tensor(y[t - L:t], dtype=torch.float32)
    olcek = gec.mean().clamp(min=1.0)
    return {
        "hat": torch.tensor([hat_i]),
        "y_gecmis": (gec / olcek)[None],
        "x_gecmis": torch.tensor(x[t - L:t])[None],
        "x_gelecek": torch.tensor(x[t:t + H])[None],
        "y_hafta_once": torch.tensor(y[t - L:t - L + H] / olcek.item(), dtype=torch.float32)[None],
    }, olcek.item()


@torch.no_grad()
def tahmin(k, hat_i, t, x=None):
    b, olcek = girdi(hat_i, t, x)
    return MODEL[k](b)[0].clamp(min=0).numpy() * olcek


def wape(p, g):
    return 100 * np.abs(p - g).sum() / max(g.sum(), 1)


# ---------------------------------------------------------------------------
# Sunum katmanı: seçenekler, sayı ve tarih biçimi, tatil adları
# ---------------------------------------------------------------------------

GUN_ADLARI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
GUN_KISA = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
AY_ADLARI = ["", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
             "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
KISA_AD = {"lstm": "LSTM", "transformer": "Transformer", "mlp": "MLP"}
HAT_ADLARI = {"MARMARAY": "Marmaray"}
SAAT = 18  # Tahmin ekranı her hat ve günde aynı saati gösterir; sonuca göre seçilmez
ESIT_PAY = 100 / 7

# Yalnızca ad için: cümlenin çıkıp çıkmayacağına verideki tatil bilgisi karar verir
TATIL_CUMLELERI = {
    "2024-01-01": "O gün yılbaşıydı.",
    **dict.fromkeys(["2024-04-10", "2024-04-11", "2024-04-12"], "O gün Ramazan Bayramı'ydı."),
    "2024-04-23": "O gün 23 Nisan bayramıydı.",
    "2024-05-01": "O gün 1 Mayıs tatiliydi.",
    "2024-05-19": "O gün 19 Mayıs bayramıydı.",
    **dict.fromkeys(["2024-06-16", "2024-06-17", "2024-06-18", "2024-06-19"], "O gün Kurban Bayramı'ydı."),
    "2024-07-15": "O gün 15 Temmuz tatiliydi.",
}
_GUN_ZAMANLARI = [pd.Timestamp(g) for g in GUNLER]
_CIZIM_NO = count(1)


def _gecerli_hat(hedef="MARMARAY"):
    if hedef in V.hatlar:
        return hedef
    return V.hatlar[0] if V.hatlar else None


def _en_yakin_gun(hedef):
    if not GUNLER:
        return None
    if hedef in GUNLER:
        return hedef
    hedef_ts = pd.Timestamp(hedef)
    en_yakin_i = min(
        range(len(_GUN_ZAMANLARI)),
        key=lambda i: abs((_GUN_ZAMANLARI[i] - hedef_ts).days),
    )
    return GUNLER[en_yakin_i]


MODEL_SIRASI = [k for k in ("lstm", "transformer", "mlp") if k in MODEL]
ANA_MODEL = "lstm"  # ekranda "model" denen tek model
ORNEK = (_gecerli_hat("MARMARAY"), _en_yakin_gun("2024-04-10"))
SENARYO_ORNEK = (_gecerli_hat("M2"), _en_yakin_gun("2024-03-05"))
TATIL_ORNEGI, YAGMUR_ORNEGI = (True, 0, 0), (False, 10, 0)  # tatil, yağış mm/saat, sıcaklık farkı
METRIK_YOLU = KOK / "outputs/metrics.json"


def _sayi_tr(deger):
    return f"{deger:,.0f}".replace(",", ".")


def _fark_sayi_tr(deger):
    if abs(deger) < 0.5:
        return "0"
    isaret = "+" if deger > 0 else "−"
    return f"{isaret}{_sayi_tr(abs(deger))}"


def _yuzde_tr(deger, isaretli=False, ondalik=1):
    metin = f"{abs(deger):.{ondalik}f}".replace(".", ",")
    if not isaretli or abs(deger) < 0.5 * 10 ** (-ondalik):
        return f"%{metin}"
    return f"{'+' if deger > 0 else '−'}%{metin}"


def _ondalik_tr(deger):
    return f"{deger:g}".replace(".", ",")


def _yuvarla(deger):
    """Ana ekrandaki sayının değeri: 10.000 ve üstü bine, 1.000 ve üstü yüze yuvarlanır."""
    deger = float(deger)
    if round(deger) < 1000:
        return round(deger)
    return round(deger, -2) if deger < 9950 else round(deger, -3)


def _kisa_sayi(deger):
    """47.496 -> '47 bin', 3.214 -> '3,2 bin', 640 -> '640'."""
    d = _yuvarla(deger)
    return f"{_ondalik_tr(d / 1000)} bin" if d >= 1000 else str(int(d))


def _hat_adi(hat):
    return HAT_ADLARI.get(hat, hat)


def _tarih_tr(ts, yil=True):
    yil_metni = f" {ts.year}" if yil else ""
    return f"{ts.day} {AY_ADLARI[ts.month]}{yil_metni} {GUN_ADLARI[ts.day_of_week]}"


def _tatil_adi(t):
    """Günün takvim özelliği: 'tatil', 'arife' ya da None. Arife öğleden sonra başladığı için bütün güne bakılır."""
    for ozellik, ad in (("resmi_tatil", "tatil"), ("arife", "arife")):
        if ozellik in OZ and V.x[t:t + H, OZ[ozellik]].max() > 0.5:
            return ad
    return None


def _tatil_cumlesi(t):
    tur = _tatil_adi(t)
    if tur is None:
        return ""
    if tur == "arife":
        return "O gün arifeydi."
    return TATIL_CUMLELERI.get(str(V.zaman[t].date()), "O gün resmi tatildi.")


def _gun_secenegi(gun):
    ts = pd.Timestamp(gun)
    tatil = _tatil_adi(V.zaman.get_loc(ts))
    return (f"{_tarih_tr(ts)}{f', {tatil}' if tatil else ''}", gun)


GUN_SECENEKLERI = [_gun_secenegi(g) for g in GUNLER]
HAT_SECENEKLERI = [(_hat_adi(h), h) for h in V.hatlar]


def _dogrula(hat, gun, model=ANA_MODEL):
    """(hat sırası, gün başlangıcı, hata). Hata: (başlık, metin) ya da None."""
    if model not in MODEL:
        return None, None, ("Model dosyası bulunamadı.", "outputs/modeller klasörünü kontrol edin.")
    if not hat or hat not in V.hatlar or not gun:
        return None, None, ("Önce üstten bir hat ve gün seçin.", "")
    ts = pd.Timestamp(gun) if gun in GUNLER else None
    if ts is None or ts not in V.zaman or V.zaman.get_loc(ts) < L:
        return None, None, ("Bu gün için eksiksiz veri yok.", "Üstteki kutudan başka bir gün seçin.")
    return V.hatlar.index(hat), V.zaman.get_loc(ts), None


# ---------------------------------------------------------------------------
# Ortak ekran parçaları: soru ve cevap, resim ve kapanış satırları
# ---------------------------------------------------------------------------

AMBER, SAKIN, BITTI = "primary", "secondary", "stop"  # Gradio düğme türleri; görünüşleri CSS'te


def _dugme(tur):
    return gr.update(variant=tur)


def _yer(hat, gun, hafta_gunu=False):
    """'Marmaray, 10 Nisan.' ya da 'M2, 5 Mart Salı.'"""
    if not hat or gun not in GUNLER:
        return ""
    ts = pd.Timestamp(gun)
    gun_metni = _tarih_tr(ts, yil=False) if hafta_gunu else f"{ts.day} {AY_ADLARI[ts.month]}"
    return f"{_hat_adi(hat)}, {gun_metni}."


def _bekleyen(metin):
    """Hesap 150 ms'den uzun sürerse yerine 'Hesaplanıyor…' geçen satır."""
    return f'<span class="normal">{escape(metin)}</span><span class="bekle">Hesaplanıyor…</span>'


def _soru_html(yer, soru, aciklama):
    """Düğmeye basılmadan önce: büyük soru."""
    return (
        f'<div class="yazi-ic" data-no="{next(_CIZIM_NO)}">'
        f'<h2 class="soru"><span>{escape(yer)}</span> <span>{escape(soru)}</span></h2>'
        f'<p class="aciklama">{_bekleyen(aciklama)}</p></div>'
    )


def _cevap_html(yer, soru, cevap):
    """Sonuç: soru küçülür, cevap ekranın en büyük yazısı olur."""
    uzun = " uzun" if len(cevap) > 46 else ""
    return (
        f'<div class="yazi-ic sonuc" data-no="{next(_CIZIM_NO)}">'
        f'<h2 class="soru-kucuk">{_bekleyen(f"{yer} {soru}".strip())}</h2>'
        f'<p class="cevap{uzun}">{escape(cevap)}</p></div>'
    )


def _sahne_html(tur, resim, ozet="", kapanis1="", kapanis2="", sonuc=False):
    rol = f'role="img" aria-label="{escape(ozet, quote=True)}"' if ozet else ""
    return (
        f'<div class="sahne {tur}{" sonuc" if sonuc else ""}" data-no="{next(_CIZIM_NO)}">'
        f'<div class="resim" {rol}>{resim}</div>'
        f'<div class="kapanis"><p class="k1">{escape(kapanis1)}</p>'
        f'<div class="k2-satir"><p class="k2">{escape(kapanis2)}</p>'
        '<button type="button" class="ayrinti-bag" data-ayrinti>Ayrıntılar</button></div></div></div>'
    )


def _hata_sahnesi(hata):
    baslik, metin = hata
    metin_html = f'<p class="hata-metin">{escape(metin)}</p>' if metin else ""
    return _sahne_html(
        "hatali", f'<div class="hata" role="alert"><p class="hata-baslik">{escape(baslik)}</p>{metin_html}</div>'
    )


BEKLENMEYEN = ("Hesap tamamlanamadı.", "Hazır örnek düğmesiyle yeniden deneyin.")
BEKLENMEYEN_SENARYO = ("Hesap tamamlanamadı.", "Yukarıdaki düğmelerden biriyle yeniden deneyin.")


# ---------------------------------------------------------------------------
# Ayrıntılar paneli: tablolar, 24 saatlik çizgi grafik, dikkat ısı haritası
# ---------------------------------------------------------------------------

def _tablo_html(baslik, sutunlar, satirlar):
    basliklar = "".join(f"<th>{escape(s)}</th>" for s in sutunlar)
    govde = "".join("<tr>" + "".join(f"<td>{escape(h)}</td>" for h in s) + "</tr>" for s in satirlar)
    return (
        f'<div class="tablo-kaydir"><table class="tablo"><caption>{escape(baslik)}</caption>'
        f"<thead><tr>{basliklar}</tr></thead><tbody>{govde}</tbody></table></div>"
    )


def _ayrinti_notu(metin):
    return f'<p class="ayrinti-notu">{escape(metin)}</p>'


def _metrikleri_yukle():
    """outputs/metrics.json dosyasını çalışma zamanında okur ve segment metriklerini döndürür."""
    try:
        with METRIK_YOLU.open("r", encoding="utf-8") as f:
            segment = json.load(f).get("segment", {})
    except Exception:
        return {}
    sonuc = {}
    for k in ["mevsimsel_naif", *MODEL_SIRASI]:
        seg = segment.get(k, {})
        degerler = [seg.get(ad, {}).get("ort") for ad in ("Tümü", "Resmi tatil / arife", "Normal iş günü")]
        if None not in degerler:
            sonuc[k] = dict(zip(("tumu", "tatil", "normal"), (100.0 * float(d) for d in degerler)))
    return sonuc


def _karne_html():
    m = _metrikleri_yukle()
    if not m:
        return _ayrinti_notu("Genel sonuçlar okunamadı: outputs/metrics.json dosyasını kontrol edin.")
    return _tablo_html(
        "Tüm test dönemi (Ocak-Temmuz 2024, 9 hat): ortalama yanılma payı",
        ["", "Bütün günler", "Resmi tatil ve arife", "Normal iş günü"],
        [[KISA_AD.get(k, "Geçen haftayı kopyala"), *(_yuzde_tr(d[s]) for s in ("tumu", "tatil", "normal"))]
         for k, d in m.items()],
    )


G_EN, G_BOY = 1100, 420
G_SOL, G_SAG, G_UST, G_ALT = 84, 16, 44, 36


def _eksen_adimi(en_buyuk):
    """Yaklaşık 4 aralık veren yuvarlak eksen adımı (1, 2, 2,5 ya da 5 × 10^n)."""
    ham = max(en_buyuk, 1.0) / 4
    us = 10 ** np.floor(np.log10(ham))
    return float(next(k * us for k in (1, 2, 2.5, 5, 10) if k * us >= ham))


def _cizgi_grafik(seriler, ozet):
    """24 saatlik çizgi grafik. seriler: (ad, değerler, renk, kesikli, kalınlık)."""
    en_buyuk = max(max(float(np.max(s[1])) for s in seriler), 1.0) * 1.04
    adim = _eksen_adimi(en_buyuk)
    ust = max(en_buyuk, adim)
    gx = (G_EN - G_SOL - G_SAG) / (H - 1)
    alt_y = G_BOY - G_ALT

    def px(i):
        return G_SOL + i * gx

    def py(d):
        return alt_y - (alt_y - G_UST) * d / ust

    p = [f'<svg class="grafik" viewBox="0 0 {G_EN} {G_BOY}" role="img" aria-label="{escape(ozet, quote=True)}">']
    for k in range(int(ust // adim) + 1):
        y = py(k * adim)
        p.append(f'<line class="g-izgara" x1="{G_SOL}" y1="{y:.1f}" x2="{G_EN - G_SAG}" y2="{y:.1f}"/>')
        p.append(f'<text class="g-eksen" x="{G_SOL - 10}" y="{y + 5:.1f}" text-anchor="end">{_sayi_tr(k * adim)}</text>')
    for i in range(0, H, 3):
        p.append(f'<text class="g-eksen" x="{px(i):.1f}" y="{G_BOY - 9}" text-anchor="middle">{i:02d}:00</text>')
    for _ad, degerler, renk, kesikli, kalin in seriler:
        noktalar = " ".join(f"{px(i):.1f},{py(d):.1f}" for i, d in enumerate(degerler))
        kesik = ' stroke-dasharray="9 7"' if kesikli else ""
        p.append(
            f'<polyline points="{noktalar}" fill="none" stroke="{renk}" stroke-width="{kalin}"'
            f' stroke-linejoin="round" stroke-linecap="round"{kesik}/>'
        )
    for i in range(H):
        parcalar = "".join(
            f'<tspan dx="14" fill="{renk}">{escape(ad)}</tspan> {_sayi_tr(degerler[i])}'
            for ad, degerler, renk, _k, _w in seriler
        )
        p.append(
            f'<g class="g-saat"><rect class="g-hedef" x="{px(i) - gx / 2:.1f}" y="0" width="{gx:.1f}" height="{alt_y}"/>'
            f'<line class="g-imlec" x1="{px(i):.1f}" y1="{G_UST}" x2="{px(i):.1f}" y2="{alt_y}"/>'
            f'<text class="g-ipucu" x="{G_SOL}" y="24">{i:02d}:00{parcalar}</text></g>'
        )
    p.append("</svg>")
    return "".join(p)


def _anahtar(seriler):
    return "".join(
        '<span class="anahtar-oge"><svg class="cizgi-ornegi" viewBox="0 0 34 10" aria-hidden="true">'
        f'<line x1="2" y1="5" x2="32" y2="5" stroke="{renk}" stroke-width="{kalin}"'
        f'{" stroke-dasharray=" + chr(34) + "7 5" + chr(34) if kesikli else ""}/></svg>{escape(ad)}</span>'
        for ad, _d, renk, kesikli, kalin in seriler
    )


_ISI_RENKLERI = np.array([[20, 41, 58], [27, 85, 96], [69, 205, 187], [255, 255, 255]], dtype=float)


def _isi_resmi(a):
    """Dikkat matrisini (H, L) lacivert-turkuaz-beyaz skalada PNG veri adresine çevirir."""
    oran = a / max(float(a.max()), 1e-9)
    duraklar = np.linspace(0, 1, len(_ISI_RENKLERI))
    rgb = np.stack([np.interp(oran, duraklar, _ISI_RENKLERI[:, k]) for k in range(3)], axis=-1)
    tampon = BytesIO()
    Image.fromarray(rgb.round().astype(np.uint8)).save(tampon, format="PNG")
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode("ascii")


def _isi_haritasi(a, gunler, ozet):
    ust, boy = 34, 330
    gen = (G_EN - G_SOL - G_SAG) / 7
    p = [
        '<p class="ayrinti-baslik">Saat saat dikkat haritası</p>',
        f'<div class="grafik-kaydir"><svg class="grafik" viewBox="0 0 {G_EN} {ust + boy + 6}" role="img" '
        f'aria-label="{escape(ozet, quote=True)}">',
        f'<image href="{_isi_resmi(a)}" x="{G_SOL}" y="{ust}" width="{G_EN - G_SOL - G_SAG}" height="{boy}" '
        'preserveAspectRatio="none" style="image-rendering:pixelated"/>',
    ]
    for i, ts in enumerate(gunler):
        x = G_SOL + i * gen
        p.append(
            f'<text class="g-eksen" x="{x + gen / 2:.1f}" y="22" text-anchor="middle">'
            f"{ts.day} {AY_ADLARI[ts.month]} {GUN_KISA[ts.day_of_week]}</text>"
        )
        if i:
            p.append(f'<line x1="{x:.1f}" y1="{ust}" x2="{x:.1f}" y2="{ust + boy}" stroke="#fff" stroke-opacity="0.45"/>')
    for saat in (0, 6, 12, 18):
        y = ust + boy * (saat + 0.5) / 24
        p.append(f'<text class="g-eksen" x="{G_SOL - 10}" y="{y + 6:.1f}" text-anchor="end">{saat:02d}:00</text>')
    p.append("</svg></div>")
    p.append(_ayrinti_notu(
        "Soldan sağa son 7 gün, yukarıdan aşağı tahmin edilen saat. Parlak yer: modelin çok baktığı saat."
    ))
    return "".join(p)


# ---------------------------------------------------------------------------
# Tahmin: üç tren (geçen hafta, model, gerçek), saat 18:00
# ---------------------------------------------------------------------------

TAHMIN_NOTU = "Tahmin yapılınca burada 24 saatlik grafik ve günün tablosu görünür."
VAGON_BOYLARI = (100, 250, 500, 1000, 2500, 5000, 10000)


def _tren_html(sinif, ad, deger, en_uzun, vagon):
    """Uzunluğu değerle tam orantılı, eşit vagonlara bölünmüş tren; deger None ise boş ray."""
    if deger is None:
        ray, sayi = '<div class="yol bos"></div>', "?"
    else:
        adet = max(deger / vagon, 1e-6)
        vagonlar = []
        for i in range(int(np.ceil(adet))):
            kalan = min(adet - i, 1.0)
            pencere = 2 if kalan > 0.85 else 1 if kalan > 0.5 else 0
            bosluk = " - 4px" if i + 1 < adet else ""
            vagonlar.append(
                f'<span class="vagon" style="left:{100 * i / adet:.3f}%;width:calc({100 * kalan / adet:.3f}%{bosluk})">'
                + "<i></i>" * pencere + "</span>"
            )
        ray = (f'<div class="yol"><div class="tren" style="width:{100 * deger / en_uzun:.3f}%">'
               f'{"".join(vagonlar)}</div></div>')
        sayi = _kisa_sayi(deger)
    return (f'<div class="tren-satiri {sinif}"><span class="tren-ad">{escape(ad)}</span>{ray}'
            f'<span class="tren-sayi">{sayi}</span></div>')


def _trenler_html(gecen, model=None, gercek=None):
    en_uzun = max(gecen, model or 0, gercek or 0, 1.0)
    vagon = next((v for v in VAGON_BOYLARI if en_uzun / v <= 16), VAGON_BOYLARI[-1])
    kilavuz = "" if gercek is None else (
        f'<div class="kilavuz"><span style="left:{100 * gercek / en_uzun:.3f}%"></span></div>'
    )
    return (
        '<div class="trenler">'
        + _tren_html("t-gecen", "Geçen hafta, aynı saat", gecen, en_uzun, vagon)
        + _tren_html("t-model", "Modelin tahmini", model, en_uzun, vagon)
        + _tren_html("t-gercek", "Gerçekte binen", gercek, en_uzun, vagon)
        + f'{kilavuz}</div><p class="resim-notu">Her vagon {_kisa_sayi(vagon)} yolcuyu gösterir.</p>'
    )


def _tahmin_kapanis1(t, gecen, model, gercek):
    tatil = _tatil_cumlesi(t)
    n = _kisa_sayi(gecen)
    if abs(gecen - gercek) < abs(model - gercek):
        metin = f"Bu saatte geçen hafta daha yakındı: {n} kişi."
    elif _yuvarla(gecen) == _yuvarla(model):
        metin = f"Geçen hafta da aynı saatte {n} kişi binmişti."
    elif not tatil and _tatil_adi(t - L):
        tur = {"tatil": "tatildi", "arife": "arifeydi"}[_tatil_adi(t - L)]
        metin = f"Geçen hafta aynı gün {tur}. Ona bakıp plan yapsak {n} kişi beklerdik."
    else:
        metin = f"Geçen haftaya bakıp plan yapsak {n} kişi beklerdik."
    return f"{tatil} {metin}".strip()


def _tahmin_kapanis2(model_wape, naif_wape):
    m, n = f"{model_wape:.0f}", f"{naif_wape:.0f}"
    if m == n:
        return f"Günün tamamında model de geçen hafta da 100 yolcuda {m} kişi yanıldı."
    return f"Günün tamamında model 100 yolcuda {m} kişi yanıldı. Geçen haftayı kopyalasak {n} kişi olurdu."


def _tahmin_sorusu(hat, gun):
    return _soru_html(
        _yer(hat, gun), f"Saat {SAAT}:00'de kaç kişi binecek?",
        "Model bu günü hiç görmedi. Önce tahmin etsin, sonra gerçeğe bakalım.",
    )


def onceki_tahmin(hat, gun):
    """Düğmeye basılmadan önce: (yazı, resim, ayrıntı, hazır örnek düğmesi)."""
    hat_i, t, hata = _dogrula(hat, gun)
    if hata:
        return _tahmin_sorusu(hat, gun), _hata_sahnesi(hata), "", _dugme(AMBER)
    gecen = float(np.nan_to_num(V.y[t - L + SAAT, hat_i]))
    sahne = _sahne_html(
        "s-tahmin", _trenler_html(gecen),
        f"Geçen hafta aynı saatte {_kisa_sayi(gecen)} kişi bindi. Modelin tahmini ve gerçek sayı henüz gösterilmiyor.",
    )
    return _tahmin_sorusu(hat, gun), sahne, _ayrinti_notu(TAHMIN_NOTU), _dugme(AMBER)


def ayrinti_tahmin(hat, gun, secilen):
    """24 saatlik çizgi grafik ve günün tablosu."""
    hat_i, t, hata = _dogrula(hat, gun)
    if hata:
        return _ayrinti_notu(" ".join(hata).strip())
    y = np.nan_to_num(V.y[:, hat_i])
    gercek, naif = y[t:t + H], y[t - L:t - L + H]
    tahminler = {k: tahmin(k, hat_i, t) for k in MODEL_SIRASI if k in (secilen or [])}

    # Çizim sırası: ana model ve gerçek en üstte kalır
    seriler = [("Geçen hafta", naif, RENK["naif"], True, 4)]
    seriler += [(KISA_AD[k], p, RENK[k], False, 5 if k == ANA_MODEL else 3) for k, p in reversed(tahminler.items())]
    seriler.append(("Gerçek", gercek, RENK["gercek"], False, 4))

    baslik = f"{_hat_adi(hat)}, {_tarih_tr(V.zaman[t])}"
    toplam = float(gercek.sum())
    satirlar = [["Gerçekte olan", _sayi_tr(gercek[SAAT]), _sayi_tr(toplam), "", ""]] + [
        [ad, _sayi_tr(p[SAAT]), _sayi_tr(p.sum()), _fark_sayi_tr(float(p.sum()) - toplam), _yuzde_tr(float(wape(p, gercek)))]
        for ad, p in [("Geçen haftayı kopyala", naif), *((AD[k], p) for k, p in tahminler.items())]
    ]
    return (
        f'<p class="ayrinti-baslik">{escape(baslik)}: saat saat yolcu (turnike geçişi)</p>'
        f'<div class="anahtar">{_anahtar(reversed(seriler))}</div>'
        f'<div class="grafik-kaydir">{_cizgi_grafik(seriler, f"{baslik}: gerçek, geçen hafta ve model tahminleri")}</div>'
        + _tablo_html(
            f"{baslik}: saat {SAAT}:00 ve gün toplamı",
            ["", f"Saat {SAAT}:00", "Gün toplamı", "Gerçekten fark", "Yanılma payı (WAPE)"], satirlar,
        )
    )


def sekil_tahmin(hat, gun, secilen):
    """(yazı, resim, ayrıntı, hazır örnek düğmesi)"""
    hat_i, t, hata = _dogrula(hat, gun)
    if hata:
        return _tahmin_sorusu(hat, gun), _hata_sahnesi(hata), "", _dugme(AMBER)
    try:
        y = np.nan_to_num(V.y[:, hat_i])
        gercek, naif = y[t:t + H], y[t - L:t - L + H]
        p = tahmin(ANA_MODEL, hat_i, t)
        gecen_18, model_18, gercek_18 = float(naif[SAAT]), float(p[SAAT]), float(gercek[SAAT])
        m, g = _kisa_sayi(model_18), _kisa_sayi(gercek_18)
        cevap = f"Model {m} dedi, gerçek de {g} çıktı." if m == g else f"Model {m} dedi, gerçek {g} çıktı."
        return (
            _cevap_html(_yer(hat, gun), f"Saat {SAAT}:00'de kaç kişi binecek?", cevap),
            _sahne_html(
                "s-tahmin", _trenler_html(gecen_18, model_18, gercek_18),
                f"Üç tren: geçen hafta {_kisa_sayi(gecen_18)}, modelin tahmini {m}, gerçekte binen {g} kişi.",
                _tahmin_kapanis1(t, gecen_18, model_18, gercek_18),
                _tahmin_kapanis2(float(wape(p, gercek)), float(wape(naif, gercek))),
                sonuc=True,
            ),
            ayrinti_tahmin(hat, gun, secilen),
            _dugme(BITTI if (hat, gun) == ORNEK else AMBER),
        )
    except Exception:
        traceback.print_exc()
        return _tahmin_sorusu(hat, gun), _hata_sahnesi(BEKLENMEYEN), "", _dugme(AMBER)


# ---------------------------------------------------------------------------
# Senaryo: iki kalabalık silüeti (gün olduğu gibi ve tek bilgi değişince)
# ---------------------------------------------------------------------------

DONEMLER = [("Sabah 7-10 arası", 7, 10), ("Öğlen 12-17 arası", 12, 17), ("Akşam 17-20 arası", 17, 20)]


def _yuzde_fark(once, sonra):
    return 100.0 * (float(sonra) - float(once)) / max(float(once), 1.0)


def _senaryo_uc_model_hesapla(hat_i, t, x, secili_model=None, secili_p0=None, secili_p1=None):
    """Aynı senaryo için tüm yüklü modellerin günlük toplam ve sabah zirvesi (07–09) değişimlerini hesaplar."""
    satirlar = []
    for k in MODEL_SIRASI:
        if k == secili_model and secili_p0 is not None and secili_p1 is not None:
            p0_k, p1_k = secili_p0, secili_p1
        else:
            p0_k, p1_k = tahmin(k, hat_i, t), tahmin(k, hat_i, t, x)
        satirlar.append({
            "kod": k,
            "gunluk_fark": _yuzde_fark(p0_k.sum(), p1_k.sum()),
            "sabah_fark": _yuzde_fark(p0_k[7:10].sum(), p1_k[7:10].sum()),
        })
    return satirlar


def _senaryo_metinleri(tatil, yagis_mm, sicaklik_fark):
    """(cümle başındaki koşul, soru, resimdeki ad); değişiklik yoksa koşul boş."""
    if bool(tatil) + (yagis_mm > 0) + (sicaklik_fark != 0) > 1:
        return "Bu koşullarda", "Bu koşullarda kaç kişi binerdi?", "Yeni koşullar"
    if tatil:
        return "Tatil olsaydı", "Tatil olsaydı kaç kişi binerdi?", "Tatil olsaydı"
    if yagis_mm > 0:
        kosul = f"{_ondalik_tr(yagis_mm)} mm yağsaydı"
        return kosul, "Bütün gün yağmur yağsaydı kaç kişi binerdi?", kosul
    if sicaklik_fark != 0:
        derece, yon = f"{abs(sicaklik_fark):g} °C", "sıcak" if sicaklik_fark > 0 else "soğuk"
        kosul = f"Hava {derece} daha {yon} olsaydı"
        return kosul, f"{kosul} kaç kişi binerdi?", f"{derece} daha {yon}"
    return "", "Kaç kişi binerdi?", "Yeni koşullar"


def _senaryo_cumleleri(kosul, once, sonra, tatil_etkisiz, tatil, yagis_mm):
    """(cevap, kapanış 1, kapanış 2)"""
    kapanis2 = "İki sayı da modelin tahmini."
    if yagis_mm > 0:
        siddet = ", yani çok şiddetli" if yagis_mm >= 10 else ""
        kapanis2 += f" Yağmur: gün boyu saatte {_ondalik_tr(yagis_mm)} mm{siddet}."
    if not kosul:
        return "Hiçbir şey değişmedi, tahmin aynı kaldı.", "", kapanis2
    if tatil_etkisiz:
        return "Bu gün zaten tatil, tahmin değişmiyor.", "", kapanis2
    fark = _yuzde_fark(once, sonra)
    if abs(fark) < 0.5:
        return f"{kosul} yolcu sayısı neredeyse değişmezdi.", "", kapanis2
    kisi, oran = _kisa_sayi(abs(sonra - once)), _yuzde_tr(fark, ondalik=0)
    if fark > 0:
        return (f"{kosul} {kisi} kişi daha çok binerdi.",
                f"Günün yolcusu {oran} artardı. Daha çok sefer gerekebilir.", kapanis2)
    yorum = {"Tatil olsaydı": "Tatil günü daha az sefer yetebilir."}.get(kosul, "Daha az sefer yetebilir.")
    if yagis_mm > 0 and kosul != "Bu koşullarda":
        yorum = "Yağmur da sefer planını değiştirir."
    return f"{kosul} {kisi} kişi daha az binerdi.", f"Günün yolcusu {oran} azalırdı. {yorum}", kapanis2


def _en_cok_degisen_donem(p0, p1):
    """Günün üç bölümünden oransal değişimi en büyük olan: (ad, ilk saat, son saat, % fark)."""
    farklar = [(ad, a, b, _yuzde_fark(p0[a:b].sum(), p1[a:b].sum())) for ad, a, b in DONEMLER]
    return max(farklar, key=lambda f: abs(f[3]))


def _etiket_yeri(p0, p1, a, b, en_buyuk):
    """Dönem etiketinin direği ve yönü: (saat, sağda mı, üstte yer açılacak mı).

    Etiket yaklaşık 6 saat genişliğinde ve en kısa ekranda resmin üst dörtte birini kaplar;
    altında kalabalık olmayan bir yer aranır, yoksa resmin üstünde boşluk açılır.
    """
    saatler = np.arange(H)
    zarf = np.maximum(p0, p1) / en_buyuk
    fark = np.abs(p1 - p0)
    adaylar = []
    for saat in np.arange(a, b - 0.75, 0.5):
        for sagda in (True, False):
            bas, son = (saat + 0.2, saat + 6.4) if sagda else (saat - 6.4, saat - 0.2)
            if bas < 0 or son > H - 1:
                continue
            if np.interp(np.linspace(bas, son, 60), saatler, zarf).max() <= 0.74:
                adaylar.append((float(np.interp(saat, saatler, fark)), float(saat), sagda))
    if adaylar:
        _fark, saat, sagda = max(adaylar)
        return saat, sagda, False
    saat = float(a + int(np.argmax(fark[a:b])))
    return saat, saat < 12, True


def _kalabalik_html(p0, p1=None, ad=""):
    en_buyuk = max(float(p0.max()), float(p1.max()) if p1 is not None else 0.0, 1.0)

    def noktalar(p):
        return " ".join(f"{1000 * i / (H - 1):.1f},{1000 * (1 - float(d) / en_buyuk):.1f}" for i, d in enumerate(p))

    def katman(sinif, icerik):
        return f'<svg class="{sinif}" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">{icerik}</svg>'

    kenar = f'<polyline points="{noktalar(p0)}" class="kenar"/>'
    katmanlar = katman("k-gun", f'<polygon points="0,1000 {noktalar(p0)} 1000,1000"/>')
    etiket, tavan = "", False
    if p1 is not None:
        katmanlar += katman("k-senaryo", f'<polygon points="0,1000 {noktalar(p1)} 1000,1000"/>')
        donem, a, b, fark = _en_cok_degisen_donem(p0, p1)
        if abs(fark) >= 1:
            saat, sagda, tavan = _etiket_yeri(p0, p1, a, b, en_buyuk)
            orta = np.interp(saat, np.arange(H), (p0 + p1) / 2) / en_buyuk
            etiket = (
                f'<div class="donem {"sagda" if sagda else "solda"}" style="--x:{100 * saat / (H - 1):.2f}%;--y:{1 - orta:.4f}">'
                f'<span class="direk"></span><span class="donem-yazi">{escape(donem)}<br>'
                f'{_yuzde_tr(fark, ondalik=0)} daha {"az" if fark < 0 else "çok"}</span></div>'
            )
    katmanlar += katman("k-kenar", kenar)
    saatler = "".join(
        f'<span style="left:{100 * s / (H - 1):.2f}%">{yazi}</span>'
        for s, yazi in ((8, "sabah 8"), (12, "öğlen 12"), (18, "akşam 18"))
    )

    def blok(sinif, ad, sayi):
        return (f'<div class="blok {sinif}"><span class="blok-ad">{escape(ad)}</span>'
                f'<span class="blok-sayi">{sayi}</span></div>')

    ikinci = blok("b-bos", "Bir bilgi değişseydi", "?") if p1 is None else blok("b-senaryo", ad, _kisa_sayi(p1.sum()))
    return (
        f'<div class="kalabalik{" tavanli" if tavan else ""}"><div class="cizim"><div class="alanlar-ic">{katmanlar}</div>'
        f'{etiket}</div><div class="saatler">{saatler}</div></div>'
        f'<div class="bloklar">{blok("b-gun", "Gün olduğu gibi", _kisa_sayi(p0.sum()))}{ikinci}</div>'
    )


def _senaryo_sorusu(hat, gun):
    return _soru_html(
        _yer(hat, gun, True), "Tatil ya da yağmur olsaydı kaç kişi binerdi?",
        "Her şey aynı kalıyor, yalnızca tek bir bilgi değişiyor.",
    )


SENARYO_NOTU = "Senaryo çalışınca burada üç modelin cevabı yan yana görünür."


def onceki_senaryo(hat, gun):
    """Düğmeye basılmadan önce: (yazı, resim, tablo, tatil düğmesi, yağmur düğmesi)."""
    hat_i, t, hata = _dogrula(hat, gun)
    if hata:
        return _senaryo_sorusu(hat, gun), _hata_sahnesi(hata), "", _dugme(AMBER), _dugme(SAKIN)
    p0 = tahmin(ANA_MODEL, hat_i, t)
    sahne = _sahne_html(
        "s-senaryo", _kalabalik_html(p0),
        f"Model gün olduğu gibi kalırsa {_kisa_sayi(p0.sum())} kişi bekliyor. Bir bilgi değişince kaç olacağı henüz gösterilmiyor.",
    )
    return _senaryo_sorusu(hat, gun), sahne, _ayrinti_notu(SENARYO_NOTU), _dugme(AMBER), _dugme(SAKIN)


def _senaryo_dugmeleri(hat, gun, model, *kosullar):
    """Ekranda hazır örnek varsa onun düğmesi biter, öbürü sıradaki olur."""
    if (hat, gun, model) == (*SENARYO_ORNEK, ANA_MODEL):
        if kosullar == TATIL_ORNEGI:
            return _dugme(BITTI), _dugme(AMBER)
        if kosullar == YAGMUR_ORNEGI:
            return _dugme(AMBER), _dugme(BITTI)
    return _dugme(AMBER), _dugme(SAKIN)


def sekil_senaryo(hat, gun, model, tatil, yagis_mm, sicaklik_fark):
    """(yazı, resim, üç model tablosu, tatil düğmesi, yağmur düğmesi)"""
    hat_i, t, hata = _dogrula(hat, gun, model)
    if hata:
        return _senaryo_sorusu(hat, gun), _hata_sahnesi(hata), "", _dugme(AMBER), _dugme(SAKIN)
    try:
        x = V.x.copy()
        s = slice(t, t + H)
        zaten_tatil = "resmi_tatil" in OZ and V.x[t, OZ["resmi_tatil"]] > 0.5
        if tatil:
            x[s, OZ["resmi_tatil"]] = 1.0
        if yagis_mm > 0:
            x[s, OZ["yagis"]] = np.log1p(yagis_mm)
        x[s, OZ["sicaklik"]] += sicaklik_fark / 8.0

        p0, p1 = tahmin(model, hat_i, t), tahmin(model, hat_i, t, x)
        once, sonra = float(p0.sum()), float(p1.sum())
        kosul, soru, ad = _senaryo_metinleri(tatil, yagis_mm, sicaklik_fark)
        tatil_etkisiz = bool(tatil and zaten_tatil and yagis_mm == 0 and sicaklik_fark == 0)
        cevap, kapanis1, kapanis2 = _senaryo_cumleleri(kosul, once, sonra, tatil_etkisiz, tatil, yagis_mm)
        uc_model = _senaryo_uc_model_hesapla(hat_i, t, x, model, p0, p1)
        tablo = _tablo_html(
            f"{_hat_adi(hat)}, {_tarih_tr(V.zaman[t])}. Üç modelin aynı soruya cevabı, {ad[0].lower() + ad[1:]}",
            ["", "Gün toplamı", "Sabah 7-10 arası"],
            [[AD[r["kod"]], _yuzde_tr(r["gunluk_fark"], isaretli=True), _yuzde_tr(r["sabah_fark"], isaretli=True)]
             for r in uc_model],
        ) + _ayrinti_notu(f"{KISA_AD[model]} gün toplamı: olduğu gibi {_sayi_tr(once)}, değişince {_sayi_tr(sonra)} yolcu.")
        return (
            _cevap_html(_yer(hat, gun, True), soru, cevap),
            _sahne_html(
                "s-senaryo", _kalabalik_html(p0, p1, ad),
                f"Gün olduğu gibi {_kisa_sayi(once)}, {ad} {_kisa_sayi(sonra)} kişi.",
                kapanis1, kapanis2, sonuc=True,
            ),
            tablo, *_senaryo_dugmeleri(hat, gun, model, tatil, yagis_mm, sicaklik_fark),
        )
    except Exception:
        traceback.print_exc()
        return _senaryo_sorusu(hat, gun), _hata_sahnesi(BEKLENMEYEN_SENARYO), "", _dugme(AMBER), _dugme(SAKIN)


# ---------------------------------------------------------------------------
# Dikkat haritası: son 7 gün, sütun boyu modelin o güne verdiği pay
# ---------------------------------------------------------------------------

DIKKAT_NOTU = "Sonuç gelince burada saat saat dikkat haritası görünür."
ESIT_BOY = 50  # düğmeye basılmadan önceki eşit sütunların boyu (%)


def _gunler_html(gunler, hedef, paylar=None, odak=None):
    en_cok = float(np.max(paylar)) if paylar is not None else 0.0
    en_az = float(np.min(paylar)) if paylar is not None else 0.0
    digerleri = [float(p) for i, p in enumerate(paylar) if i != odak] if paylar is not None else []
    sutunlar, sayilar, adlar = [], [], []
    for i, ts in enumerate(gunler):
        ana = " ana" if i == odak else ""
        if paylar is None:
            sutunlar.append(f'<span class="gun-sutun esit" style="height:{ESIT_BOY}%"></span>')
            sayilar.append(f'<span class="pay" style="bottom:{ESIT_BOY}%">?</span>')
        else:
            pay = float(paylar[i])
            boy = 100 * pay / en_cok
            parlaklik = 0.25 + 0.30 * (pay - en_az) / max(max(digerleri) - en_az, 1e-9)
            renk = "" if ana else f";background:rgba(69,205,187,{parlaklik:.2f})"
            sutunlar.append(
                f'<span class="gun-sutun{ana}" style="height:{boy:.2f}%;--ilk:{ESIT_BOY / boy:.3f};--sira:{i}{renk}"></span>'
            )
            sayilar.append(f'<span class="pay{ana}" style="bottom:{boy:.2f}%">{_yuzde_tr(pay, ondalik=0)}</span>')
        adlar.append(_gun_adi_html(ts, ana))
    ark = "" if odak is None else f'<div class="ark" style="--gun:{odak}"><span class="ok"></span></div>'
    return (
        '<div class="gun-alani">'
        f'<div class="gun-izgara sutunlar">{"".join(sutunlar)}<span class="hedef-gun">tahmin edilen gün</span></div>'
        f'<div class="gun-izgara sayilar">{"".join(f"<span>{s}</span>" for s in sayilar)}</div>{ark}</div>'
        f'<div class="gun-izgara adlar">{"".join(adlar)}{_gun_adi_html(hedef, " hedef")}</div>'
    )


def _gun_adi_html(ts, sinif=""):
    return (
        f'<span class="gun-adi{sinif}"><span>{ts.day} <span class="genis">{AY_ADLARI[ts.month]}</span>'
        f'<span class="dar">{AY_ADLARI[ts.month][:3]}</span></span>'
        f'<span class="genis">{GUN_ADLARI[ts.day_of_week]}</span><span class="dar">{GUN_KISA[ts.day_of_week]}</span></span>'
    )


DIKKAT_SORUSU = "Model tahmin ederken en çok hangi güne baktı?"


def _dikkat_sorusu(hat, gun):
    return _soru_html(_yer(hat, gun), DIKKAT_SORUSU, "Model son 7 günü görüyor ama her güne aynı önemi vermiyor.")


def onceki_dikkat(hat, gun):
    """Düğmeye basılmadan önce: (yazı, resim, ayrıntı, hazır örnek düğmesi)."""
    _hat_i, t, hata = _dogrula(hat, gun)
    if hata:
        return _dikkat_sorusu(hat, gun), _hata_sahnesi(hata), "", _dugme(AMBER)
    gunler = [V.zaman[t - L + 24 * i] for i in range(7)]
    sahne = _sahne_html(
        "s-dikkat", _gunler_html(gunler, V.zaman[t]),
        "Son 7 gün eşit boyda. Modelin hangi güne çok baktığı henüz gösterilmiyor.",
    )
    return _dikkat_sorusu(hat, gun), sahne, _ayrinti_notu(DIKKAT_NOTU), _dugme(AMBER)


def sekil_dikkat(hat, gun):
    """(yazı, resim, ısı haritası, hazır örnek düğmesi)"""
    hat_i, t, hata = _dogrula(hat, gun)
    if hata:
        return _dikkat_sorusu(hat, gun), _hata_sahnesi(hata), "", _dugme(AMBER)
    try:
        b, _ = girdi(hat_i, t)
        with torch.no_grad():
            MODEL["lstm"](b)
        a = MODEL["lstm"].son_dikkat[0].numpy()  # (H, L)

        paylar = 100.0 * a.mean(axis=0).reshape(7, 24).sum(axis=1)
        gunler = [V.zaman[t - L + 24 * i] for i in range(7)]
        en_cok = int(np.argmax(paylar))
        gun_adi, pay = _tarih_tr(gunler[en_cok], yil=False), _yuzde_tr(paylar[en_cok], ondalik=0)
        esit = f"Eşit baksaydı her güne {_yuzde_tr(ESIT_PAY, ondalik=0)} düşerdi."
        # Belirgin odak için en çok bakılan günün payı eşit payın en az 1,5 katı olmalı
        odak = en_cok if paylar[en_cok] >= 1.5 * ESIT_PAY else None
        if odak is None:
            cevap = "Tek bir güne takılmadı, günlere yakın önem verdi."
            kapanis1, kapanis2 = f"En çok baktığı günün payı bile {pay}. {esit}", ""
        else:
            cevap = f"En çok {gun_adi} gününe baktı."
            kapanis2 = f"Kalan %{100 - round(float(paylar[en_cok]))} diğer altı güne dağıldı."
            if _tatil_adi(t) == "tatil" and gunler[en_cok].day_of_week == 6:
                kapanis1 = "Pazar da tatil gibi, sabah işe gidenin az olduğu bir gün."
                kapanis2 = f"Bu bizim yorumumuz, model nedenini söylemez. {kapanis2}"
            else:
                kapanis1 = f"Bu günün payı {pay}. {esit}"
        ozet = "Son 7 günün payları: " + ", ".join(
            f"{_tarih_tr(ts, yil=False)} {_yuzde_tr(p, ondalik=0)}" for ts, p in zip(gunler, paylar)
        ) + "."
        return (
            _cevap_html(_yer(hat, gun), DIKKAT_SORUSU, cevap),
            _sahne_html("s-dikkat", _gunler_html(gunler, V.zaman[t], paylar, odak), ozet, kapanis1, kapanis2, sonuc=True),
            _isi_haritasi(a, gunler, f"{_hat_adi(hat)}, {_tarih_tr(V.zaman[t])}: saat saat dikkat haritası"),
            _dugme(BITTI if (hat, gun) == ORNEK else AMBER),
        )
    except Exception:
        traceback.print_exc()
        return _dikkat_sorusu(hat, gun), _hata_sahnesi(BEKLENMEYEN), "", _dugme(AMBER)


# ---------------------------------------------------------------------------
# Hazır örnekler (canlı sunum için tek tıkla)
# ---------------------------------------------------------------------------

def ornek_tahmin():
    return *ORNEK, MODEL_SIRASI, *sekil_tahmin(*ORNEK, MODEL_SIRASI)


def _ornek_senaryo(kosullar):
    secim = (*SENARYO_ORNEK, ANA_MODEL, *kosullar)
    return *secim, *sekil_senaryo(*secim)


def ornek_senaryo_tatil():
    return _ornek_senaryo(TATIL_ORNEGI)


def ornek_senaryo_yagmur():
    return _ornek_senaryo(YAGMUR_ORNEGI)


def ornek_dikkat():
    return *ORNEK, *sekil_dikkat(*ORNEK)


# ---------------------------------------------------------------------------
# Görünüm: tek, her zaman koyu tema
# ---------------------------------------------------------------------------

# Yazı tipleri Mac'te hazır gelir; Windows karşılıkları Bahnschrift ve Segoe UI
TEMA = gr.themes.Base(
    font=("Avenir Next", "Segoe UI", "Carlito", "sans-serif"),
    font_mono=("SF Mono", "Consolas", "monospace"),
).set(
    body_background_fill="#14293A",
    body_text_color="#FFFFFF",
    body_text_color_subdued="#C3D1DB",
    background_fill_primary="#1D3A50",
    background_fill_secondary="#1D3A50",
    border_color_primary="#486274",
    border_color_accent="#45CDBB",
    color_accent="#45CDBB",
    color_accent_soft="#486274",
    block_background_fill="transparent",
    block_border_width="0px",
    block_shadow="none",
    block_info_text_color="#C3D1DB",
    block_label_background_fill="transparent",
    block_label_text_color="#C3D1DB",
    block_title_text_color="#FFFFFF",
    block_title_text_weight="600",
    panel_background_fill="#0E1E2C",
    input_background_fill="#1D3A50",
    input_background_fill_focus="#1D3A50",
    input_border_color="#486274",
    input_border_color_focus="#8FA5B5",
    input_placeholder_color="#C3D1DB",
    checkbox_background_color="#14293A",
    checkbox_background_color_hover="#1D3A50",
    checkbox_background_color_focus="#14293A",
    checkbox_background_color_selected="#1C7F74",
    checkbox_border_color="#8FA5B5",
    checkbox_border_color_hover="#FFFFFF",
    checkbox_border_color_focus="#FFFFFF",
    checkbox_border_color_selected="#45CDBB",
    checkbox_border_width="2px",
    checkbox_label_background_fill="#1D3A50",
    checkbox_label_background_fill_hover="#486274",
    checkbox_label_background_fill_selected="#1D3A50",
    checkbox_label_text_color="#FFFFFF",
    checkbox_label_text_color_selected="#FFFFFF",
    slider_color="#45CDBB",
    error_background_fill="#4A2420",
    error_text_color="#FFD9CF",
    error_border_color="#4A2420",
)

# Sistem ya da Gradio koyu/açık seçse de görünüm değişmesin: iki temanın değerleri aynı
for _attr in [a for a in dir(TEMA) if a.endswith("_dark") and not a.startswith("_")]:
    if hasattr(TEMA, _attr[:-5]):
        setattr(TEMA, _attr, getattr(TEMA, _attr[:-5]))

# Renk ve ölçü değişkenleri. Sayfanın başında durur: ilk kareden itibaren lacivert, beyaz parlama yok.
HEAD = """
<meta name="color-scheme" content="dark">
<style>
:root {
  color-scheme: dark;
  --zemin: #14293A; --alan: #1D3A50; --derin: #0E1E2C;
  --metin: #FFFFFF; --ikincil: #C3D1DB; --gecmis: #8FA5B5; --siluet: #486274;
  --model: #45CDBB; --eylem: #F0AE45; --eylem-hover: #FFC466;
  --hata-metin: #FFD9CF; --hata-zemin: #4A2420;
  --tabela: "DIN Alternate", "Bahnschrift", "Avenir Next", sans-serif;
  --akis: cubic-bezier(0.23, 1, 0.32, 1);

  --k: 1;
  --yan: 56px;
  --bas: 64px;
  --ust-bosluk: calc(28px * var(--k));
  --yazi-boy: calc(140px * var(--k));
  --yazi-ara: calc(8px * var(--k));
  --dugme-ara: calc(16px * var(--k));
  --dugme-boy: calc(56px * var(--k));
  --resim-ara: calc(28px * var(--k));
  --kapanis-ara: calc(20px * var(--k));
  --kapanis-boy: calc(60px * var(--k));
  --alt-bosluk: calc(20px * var(--k));
  --y-soru: calc(46px * var(--k));
  --y-cevap: calc(54px * var(--k));
  --y-uzun: calc(48px * var(--k));
  --y-sayi: calc(40px * var(--k));
  --y-etiket: calc(24px * var(--k));
  --y-kucuk: calc(20px * var(--k));
  --tren: calc(56px * var(--k));
}
@media (max-height: 759px) {
  :root {
    --ust-bosluk: calc(20px * var(--k));
    --yazi-boy: calc(128px * var(--k));
    --yazi-ara: calc(6px * var(--k));
    --dugme-ara: calc(12px * var(--k));
    --dugme-boy: calc(52px * var(--k));
    --resim-ara: calc(20px * var(--k));
    --kapanis-ara: calc(16px * var(--k));
    --kapanis-boy: calc(56px * var(--k));
    --alt-bosluk: calc(12px * var(--k));
    --y-soru: calc(42px * var(--k));
    --y-cevap: calc(50px * var(--k));
    --y-uzun: calc(44px * var(--k));
    --y-sayi: calc(36px * var(--k));
    --y-etiket: calc(22px * var(--k));
    --tren: calc(48px * var(--k));
  }
}
@media (min-width: 1441px) and (min-height: 840px) { :root { --k: 1.07; --yan: 96px; } }
@media (min-width: 1700px) and (min-height: 980px) { :root { --k: 1.25; } }
@media (max-width: 1179px) { :root { --k: 0.8; --bas: 116px; } }
@media (max-width: 999px) { :root { --k: 1; } }
@media (max-width: 599px) {
  :root { --yan: 20px; --y-soru: 32px; --y-cevap: 32px; --y-uzun: 32px; --y-etiket: 20px; --y-sayi: 32px; --tren: 44px; }
}
html, body, gradio-app { background: var(--zemin) !important; margin: 0; }
</style>
"""

JS = """
() => {
  document.documentElement.lang = "tr";
  document.querySelectorAll(".block.yazi").forEach((el) => {
    el.setAttribute("role", "status");
    el.setAttribute("aria-atomic", "true");
  });
  // Gradio eski HTML'i yerinde günceller; yeni sonuçta hareket baştan oynasın
  const izle = new MutationObserver((kayitlar) => {
    new Set(kayitlar.map((k) => k.target)).forEach((el) => {
      el.getAnimations({ subtree: true }).forEach((a) => { a.cancel(); a.play(); });
    });
  });
  document.querySelectorAll(".block.yazi, .block.goruntu").forEach((el) => {
    izle.observe(el, { subtree: true, attributes: true, attributeFilter: ["data-no"] });
  });
  document.addEventListener("click", (olay) => {
    const oge = olay.target.closest("button");
    if (!oge) return;
    const sekme = oge.closest(".sekme");

    // Hesap başlarken: sonuç gelince Gradio parçayı yeniler, bu sınıf da silinir
    if (oge.closest(".hesapla") && sekme) {
      const yazi = sekme.querySelector(".yazi-ic");
      yazi?.classList.add("bekliyor");
      setTimeout(() => yazi?.classList.remove("bekliyor"), 10000);
    }
    // Sekmeye geri dönünce biten hareket baştan oynamasın
    if (oge.getAttribute("role") === "tab") {
      document.querySelectorAll(".yazi-ic, .sahne").forEach((el) => el.classList.add("oynadi"));
    }
    if (oge.hasAttribute("data-ayrinti") && sekme) {
      const panel = sekme.querySelector(".ayrinti");
      const baslik = panel?.querySelector("button.label-wrap");
      if (!baslik) return;
      if (!baslik.classList.contains("open")) baslik.click();
      const az = matchMedia("(prefers-reduced-motion: reduce)").matches;
      setTimeout(() => {
        panel.scrollIntoView({ behavior: az ? "auto" : "smooth", block: "start" });
        baslik.focus({ preventScroll: true });
      }, 60);
    }
  });
}
"""

# Elle kurulan senaryonun düğmesi aşağıda kaldığı için sonuca geri kaydırır
YUKARI_KAYDIR = """() => {
  const az = matchMedia("(prefers-reduced-motion: reduce)").matches;
  window.scrollTo({ top: 0, behavior: az ? "auto" : "smooth" });
}"""

CSS = """
.gradio-container {
  max-width: none !important; margin: 0 !important; padding: 0 var(--yan) !important;
  background: var(--zemin) !important; color: var(--metin); box-sizing: border-box;
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
}
.gradio-container main, .gradio-container .main, .gradio-container .wrap { max-width: none !important; }
.gradio-container .main.fillable { padding: 0 !important; }
.gradio-container .html-container { padding: 0 !important; }
.gradio-container p, .gradio-container h2 { margin: 0; }
.gradio-container .prose { max-width: none; font-size: inherit; }
footer { display: none !important; }

/* Üst satır: solda sekmeler, sağda o sekmenin kendi hattı ve günü */
.sekmeler { position: relative; gap: 0 !important; }
.sekmeler .tab-wrapper { height: 64px !important; padding: 0 !important; margin: 0 !important; }
.sekmeler .tab-container { height: 64px !important; gap: 32px; align-items: center !important; }
.sekmeler .tab-container::after { display: none !important; }
/* Gradio'nun gizli ölçüm kopyası: küçük kalsın ki sekmeler "..." menüsüne taşınmasın */
.sekmeler .tab-container.visually-hidden button { font-size: 1px !important; padding: 0 !important; min-width: 0 !important; }
.sekmeler [role="tablist"] button {
  position: relative; height: 64px !important; padding: 0 !important; border: 0 !important; border-radius: 0 !important;
  background: none !important; color: var(--ikincil) !important; font-size: 22px !important; font-weight: 600 !important;
  line-height: 1 !important; overflow: visible !important; transition: color .15s ease, transform .12s var(--akis);
}
.sekmeler [role="tablist"] button::after {
  content: "" !important; position: absolute !important; left: 0 !important; right: 0 !important; bottom: 8px !important;
  width: auto !important; height: 5px !important; background: transparent !important; animation: none !important;
}
.sekmeler [role="tablist"] button:hover, .sekmeler [role="tablist"] button[aria-selected="true"] { color: var(--metin) !important; }
.sekmeler [role="tablist"] button[aria-selected="true"]::after { background: var(--metin) !important; }
.sekmeler [role="tablist"] button:active { transform: scale(.97); }
.sekme { position: static !important; padding: 0 !important; border: 0 !important; background: none !important; }
.sekme > div { position: static !important; gap: 0 !important; }

.secimler {
  position: absolute !important; top: 0; right: 0; z-index: 5; width: auto !important; height: 64px;
  display: flex !important; flex-wrap: nowrap !important; align-items: center !important; gap: 10px !important;
}
.secimler .form {
  display: flex !important; flex-wrap: nowrap !important; gap: 10px !important; flex: none !important;
  border: 0 !important; background: none !important; box-shadow: none !important; overflow: visible !important;
}
.secimler .block { padding: 0 !important; border: 0 !important; background: none !important; box-shadow: none !important; overflow: visible !important; }
.secimler .hat { width: 150px !important; min-width: 150px !important; flex: none !important; }
.secimler .gun { width: 320px !important; min-width: 320px !important; flex: none !important; }
.secimler span[data-testid="block-info"] {
  position: absolute !important; width: 1px; height: 1px; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap;
}
.secimler .wrap { background: var(--alan) !important; border: 0 !important; border-radius: 8px !important; box-shadow: none !important; min-height: 44px; }
.secimler .wrap:hover { box-shadow: 0 0 0 2px var(--gecmis) !important; }
.secimler .wrap-inner { padding: 0 12px !important; min-height: 44px; }
.secimler input { font-size: 18px !important; font-weight: 600 !important; color: var(--metin) !important; margin: 0 !important; padding: 0 !important; text-overflow: ellipsis; }
.secimler .wrap svg { fill: var(--ikincil); color: var(--ikincil); }
.secimler .wrap:focus-within { outline: 3px solid var(--metin); outline-offset: 2px; }
.gradio-container .options { background: var(--alan) !important; border-radius: 8px !important; }
.gradio-container .options li.item { font-size: 18px; font-weight: 500; color: var(--metin) !important; padding-top: 10px; padding-bottom: 10px; }
.gradio-container .options li.item:hover, .gradio-container .options li.item.active, .gradio-container .options li.item[aria-selected="true"] { background: var(--siluet) !important; }

/* Düğmeler: amber = şimdi basılacak yer */
.gradio-container button.dugme {
  flex: none !important; width: auto !important; min-width: 0 !important; margin: 0; border: 0 !important; box-shadow: none;
  font-family: var(--font) !important; line-height: 1 !important; white-space: nowrap; color: var(--metin) !important;
  transition: background-color .15s ease, box-shadow .15s ease, transform .12s var(--akis), opacity .1s ease !important;
}
.gradio-container button.dugme:active { transform: scale(.97); }
.gradio-container button.buyuk {
  height: var(--dugme-boy) !important; padding: 0 28px !important; border-radius: 10px !important;
  font-size: calc(22px * var(--k)) !important; font-weight: 700 !important;
}
.gradio-container button.buyuk.primary { background: var(--eylem) !important; color: var(--derin) !important; }
.gradio-container button.buyuk.primary:hover { background: var(--eylem-hover) !important; }
.gradio-container button.buyuk.stop { background: transparent !important; box-shadow: inset 0 0 0 2px var(--model) !important; }
.gradio-container button.kucuk {
  height: 44px !important; padding: 0 18px !important; border-radius: 8px !important; font-size: 18px !important; font-weight: 600 !important;
}
.gradio-container button.dugme.secondary { background: var(--alan) !important; }
.gradio-container button.dugme.secondary:hover { box-shadow: 0 0 0 2px var(--gecmis) !important; }
.gradio-container button:focus-visible { outline: 3px solid var(--metin) !important; outline-offset: 2px !important; }
.sekme:has(.bekliyor) button.hesapla { opacity: .6; transition-delay: 0s, 0s, 0s, .15s !important; }

/* Ana bölüm tam bir ekran boyu; artan yükseklik resme gider */
.bolum {
  display: flex !important; flex-direction: column !important; flex-wrap: nowrap !important; gap: 0 !important;
  height: calc(100vh - var(--bas)); height: calc(100dvh - var(--bas)); min-height: calc(560px * var(--k));
  padding: var(--ust-bosluk) 0 var(--alt-bosluk) !important; box-sizing: border-box;
}
.bolum .block { padding: 0 !important; border: 0 !important; background: none !important; box-shadow: none !important; overflow: visible !important; }
.bolum .yazi { flex: none !important; height: var(--yazi-boy); }
.bolum .dugmeler {
  flex: none !important; display: flex !important; flex-wrap: nowrap !important; gap: 16px !important;
  margin: var(--dugme-ara) 0 var(--resim-ara) !important; height: var(--dugme-boy);
}
.bolum .goruntu { flex: 1 1 0 !important; min-height: 0 !important; }
.bolum .goruntu .html-container, .bolum .goruntu .goruntu { height: 100%; }

/* Soru ve cevap */
.gradio-container .soru, .gradio-container .cevap { font-family: var(--tabela); font-weight: 700; color: var(--metin); text-wrap: balance; }
.gradio-container .soru { font-size: var(--y-soru); line-height: 1.1; }
.soru > span { display: block; }
.gradio-container .aciklama { margin-top: var(--yazi-ara); font-size: var(--y-kucuk); line-height: 1.3; font-weight: 500; color: var(--ikincil); }
.gradio-container .soru-kucuk { font-family: var(--font); font-size: calc(24px * var(--k)); line-height: 1.25; font-weight: 500; color: var(--ikincil); }
.gradio-container .cevap { margin-top: var(--yazi-ara); font-size: var(--y-cevap); line-height: 1.05; }
.gradio-container .cevap.uzun { font-size: var(--y-uzun); }
.aciklama, .soru-kucuk { display: grid; }
.aciklama > span, .soru-kucuk > span { grid-area: 1 / 1; }
.bekle { visibility: hidden; }
.bekliyor .bekle { animation: gorun 1ms .15s forwards; }
.bekliyor .normal { animation: gizlen 1ms .15s forwards; }

/* Resim ve kapanış satırları */
.sahne { height: 100%; display: flex; flex-direction: column; color: var(--metin); }
.resim { flex: 1 1 0; min-height: 0; max-height: calc(460px * var(--k)); }
.kapanis { flex: none; margin-top: var(--kapanis-ara); height: var(--kapanis-boy); }
.gradio-container .k1 { min-height: 1.3em; font-size: var(--y-etiket); line-height: 1.3; font-weight: 600; color: var(--metin); text-wrap: pretty; }
.k2-satir { display: flex; align-items: baseline; justify-content: space-between; gap: 24px; }
.gradio-container .k2 { font-size: var(--y-kucuk); line-height: 1.3; font-weight: 500; color: var(--ikincil); text-wrap: pretty; }
.gradio-container .ayrinti-bag {
  flex: none; margin: -12px 0; padding: 12px 0; border: 0; background: none; cursor: pointer;
  font: 600 var(--y-kucuk)/1.3 var(--font); color: var(--metin); text-decoration: underline; text-underline-offset: 5px;
  text-decoration-color: var(--gecmis); transition: color .15s ease, transform .12s var(--akis);
}
.gradio-container .ayrinti-bag:hover { color: var(--ikincil); }
.gradio-container .ayrinti-bag:active { transform: scale(.97); }
.hata { display: inline-block; padding: 20px 28px; border-radius: 10px; background: var(--hata-zemin); }
.gradio-container .hata p { color: var(--hata-metin); font-size: 20px; line-height: 1.4; }
.gradio-container .hata .hata-baslik { font-size: 24px; font-weight: 700; }

/* Tahmin: üç tren */
.s-tahmin .resim { display: flex; flex-direction: column; --ad-en: calc(290px * var(--k)); --sayi-en: calc(140px * var(--k)); --bosluk: 24px; }
.trenler { flex: 1 1 0; min-height: 0; position: relative; display: flex; flex-direction: column; justify-content: space-between; }
.trenler::before { content: ""; }
.tren-satiri { position: relative; display: grid; grid-template-columns: var(--ad-en) minmax(0, 1fr) var(--sayi-en); column-gap: var(--bosluk); align-items: center; }
.tren-ad { font-size: var(--y-etiket); line-height: 1.2; font-weight: 600; }
.tren-sayi { font-family: var(--tabela); font-size: var(--y-sayi); line-height: 1; font-weight: 700; text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.yol { height: var(--tren); overflow: hidden; border-radius: 6px 22px 22px 6px; }
.yol.bos { border: 2px dashed var(--gecmis); box-sizing: border-box; }
.tren { position: relative; height: 100%; overflow: hidden; border-radius: 6px 22px 22px 6px; }
.vagon { position: absolute; top: 0; bottom: 0; border-radius: 6px; background: var(--renk); display: flex; justify-content: space-evenly; padding-top: calc(var(--tren) * .22); box-sizing: border-box; }
.vagon i { flex: none; width: min(calc(14px * var(--k)), 30%); height: calc(14px * var(--k)); border-radius: 2px; background: rgba(20, 41, 58, .45); }
.t-gecen { --renk: var(--gecmis); } .t-model { --renk: var(--model); } .t-gercek { --renk: var(--metin); }
.t-gecen .tren-ad, .t-gecen .tren-sayi { color: var(--ikincil); }
.t-model .tren-sayi { color: var(--model); }
.kilavuz { position: absolute; top: calc((100% - 3 * var(--tren)) / 3); bottom: var(--tren); left: calc(var(--ad-en) + var(--bosluk)); right: calc(var(--sayi-en) + var(--bosluk)); pointer-events: none; }
.kilavuz span { position: absolute; top: 0; bottom: 0; width: 0; margin-left: -2px; border-left: 2px dashed var(--metin); }
.gradio-container .resim-notu { flex: none; margin: calc(10px * var(--k)) 0 0 calc(var(--ad-en) + var(--bosluk)); font-size: var(--y-kucuk); line-height: 1.3; font-weight: 500; color: var(--ikincil); }

/* Senaryo: iki kalabalık */
.s-senaryo .resim { display: grid; grid-template-columns: minmax(0, 1fr) calc(300px * var(--k)); column-gap: calc(48px * var(--k)); }
.kalabalik { display: flex; flex-direction: column; min-height: 0; --tavan: 0px; }
.kalabalik.tavanli { --tavan: calc(var(--y-etiket) * 2.4 + 12px); }
.cizim { flex: 1 1 0; min-height: 0; position: relative; }
.alanlar-ic { position: absolute; inset: var(--tavan) 0 0 0; border-bottom: 2px solid var(--gecmis); }
.alanlar-ic svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }
.k-gun { fill: var(--siluet); } .k-senaryo { fill: var(--model); transform-origin: 50% 100%; }
.kenar { fill: none; stroke: var(--gecmis); stroke-width: 3; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
.saatler { flex: none; position: relative; height: calc(30px * var(--k)); font-size: var(--y-kucuk); line-height: 1; font-weight: 500; color: var(--ikincil); }
.saatler span { position: absolute; top: calc(10px * var(--k)); transform: translateX(-50%); white-space: nowrap; }
.donem { position: absolute; inset: 0; }
.direk { position: absolute; top: 0; left: var(--x); width: 2px; margin-left: -1px; height: calc(var(--tavan) + (100% - var(--tavan)) * var(--y)); background: var(--metin); }
.donem-yazi { position: absolute; top: -4px; font-size: var(--y-etiket); line-height: 1.2; font-weight: 600; white-space: nowrap; }
.sagda .donem-yazi { left: calc(var(--x) + 12px); }
.solda .donem-yazi { right: calc(100% - var(--x) + 12px); text-align: right; }
.bloklar { display: flex; flex-direction: column; justify-content: center; gap: calc(40px * var(--k)); padding-bottom: calc(30px * var(--k)); }
.blok { position: relative; padding-left: 26px; display: grid; gap: calc(8px * var(--k)); }
.blok::before { content: ""; position: absolute; left: 0; top: 50%; width: 10px; height: calc(56px * var(--k)); margin-top: calc(-28px * var(--k)); border-radius: 2px; background: var(--renk); box-sizing: border-box; }
.b-gun { --renk: var(--gecmis); } .b-senaryo { --renk: var(--model); } .b-bos::before { border: 2px dashed var(--gecmis); }
.blok-ad { font-size: var(--y-etiket); line-height: 1.2; font-weight: 600; }
.blok-sayi { font-family: var(--tabela); font-size: var(--y-sayi); line-height: 1; font-weight: 700; font-variant-numeric: tabular-nums; }
.b-gun .blok-ad, .b-gun .blok-sayi { color: var(--ikincil); }
.b-senaryo .blok-sayi { color: var(--model); }

/* Dikkat haritası: yedi gün ve tahmin edilen gün */
.s-dikkat .resim { display: flex; flex-direction: column; --hedef-ara: 28px; --yay: calc(30px * var(--k)); --sayi-yer: calc(var(--y-sayi) + 14px); }
.gun-alani { flex: 1 1 0; min-height: 0; position: relative; margin-top: calc(var(--yay) + var(--sayi-yer)); }
.gun-izgara { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)) calc((100% - var(--hedef-ara)) / 8 + var(--hedef-ara)); }
.gun-izgara > :nth-child(8) { margin-left: var(--hedef-ara); }
.sutunlar { position: absolute; inset: 0; align-items: end; justify-items: center; }
.gun-sutun { width: min(88px * var(--k), 72%); border-radius: 6px 6px 0 0; transform-origin: 50% 100%; }
.gun-sutun.esit { background: var(--siluet); box-shadow: inset 0 0 0 2px var(--gecmis); }
.gun-sutun.ana { background: var(--model); }
.hedef-gun {
  width: min(88px * var(--k), 100%); height: 100%; box-sizing: border-box; border: 2px dashed var(--metin); border-radius: 6px;
  display: grid; place-items: center; text-align: center; font-size: var(--y-kucuk); line-height: 1.2; font-weight: 500; color: var(--metin);
}
.sayilar { position: absolute; inset: 0; pointer-events: none; }
.sayilar > span { position: relative; }
.pay { position: absolute; left: 0; right: 0; padding-bottom: 7px; text-align: center; font-family: var(--tabela); font-size: var(--y-etiket); line-height: 1; font-weight: 700; color: var(--ikincil); font-variant-numeric: tabular-nums; }
.pay.ana { font-size: var(--y-sayi); color: var(--model); }
.ark {
  --yuva: calc((100% - var(--hedef-ara)) / 8);
  position: absolute; bottom: calc(100% + var(--sayi-yer)); height: var(--yay); box-sizing: border-box;
  left: calc(var(--yuva) * (var(--gun) + .5) - 2px); right: calc(var(--yuva) / 2 - 2px);
  border-width: 4px 4px 0; border-style: solid; border-color: var(--model); border-radius: 20px 20px 0 0;
}
.ark::after { content: ""; position: absolute; right: -4px; top: calc(100% - 1px); width: 4px; height: calc(var(--sayi-yer) - 5px); background: var(--model); }
.ok { position: absolute; left: -4px; bottom: -4px; width: 4px; }
.ok::before { content: ""; position: absolute; left: -7px; bottom: 0; width: 18px; height: 13px; background: var(--model); clip-path: polygon(0 0, 100% 0, 50% 100%); }
.adlar { flex: none; margin-top: 8px; }
.gun-adi { display: grid; justify-items: center; font-size: var(--y-kucuk); line-height: 1.25; font-weight: 500; color: var(--ikincil); white-space: nowrap; }
.gun-adi.ana { font-weight: 700; color: var(--metin); }
.gun-adi.hedef { color: var(--metin); }
.dar { display: none; }

/* Hareket: önce tahmin, sonra gerçek, en son cevap cümlesi */
.s-tahmin.sonuc .t-model .tren { animation: kay .7s var(--akis) both; }
.s-tahmin.sonuc .t-model .tren-sayi { animation: belir .2s .55s var(--akis) both; }
.s-tahmin.sonuc .t-gercek .tren { animation: kay .5s .8s var(--akis) both; }
.s-tahmin.sonuc .t-gercek .tren-sayi, .s-tahmin.sonuc .kilavuz { animation: belir .2s 1.3s var(--akis) both; }
.s-senaryo.sonuc .k-senaryo { animation: buyu .6s var(--akis) both; }
.s-senaryo.sonuc .blok-sayi { animation: belir .29s .45s var(--akis) both; }
.s-senaryo.sonuc .b-gun .blok-sayi { animation: none; }
.s-senaryo.sonuc .donem { animation: belir .29s .53s var(--akis) both; }
.s-dikkat.sonuc .gun-sutun { animation: boylan .5s calc(var(--sira) * 40ms) var(--akis) both; }
.s-dikkat.sonuc .sayilar, .s-dikkat.sonuc .ark { animation: belir .3s .75s var(--akis) both; }
.sonuc .cevap { animation: belir .29s .61s var(--akis) both; }
.sonuc .k1, .sonuc .k2 { animation: belir .29s .61s var(--akis) both; }
.sekme-tahmin .sonuc .cevap { animation: yuksel .3s 1.3s var(--akis) both; }
.sekme-tahmin .sonuc .k1, .sekme-tahmin .sonuc .k2 { animation: belir .3s 1.3s var(--akis) both; }
.sekme-dikkat .sonuc .cevap, .sekme-dikkat .sonuc .k1, .sekme-dikkat .sonuc .k2 { animation: belir .3s .8s var(--akis) both; }
.sekme .oynadi, .sekme .oynadi *, .sekme .oynadi .cevap, .sekme .oynadi .k1, .sekme .oynadi .k2 { animation: none !important; }
@keyframes belir { from { opacity: 0; } }
@keyframes yuksel { from { opacity: 0; transform: translateY(8px); } }
@keyframes kay { from { transform: translateX(-100%); } }
@keyframes buyu { from { transform: scaleY(.02); } }
@keyframes boylan { from { transform: scaleY(var(--ilk)); } }
@keyframes gorun { to { visibility: visible; } }
@keyframes gizlen { to { visibility: hidden; } }

/* Ayrıntılar: ilk ekranın altında, kapalı */
.gradio-container .ayrinti { background: var(--derin) !important; border: 0 !important; border-radius: 10px !important; margin: 16px 0 24px !important; padding: 4px 24px !important; font-size: 18px; }
.ayrinti button.label-wrap { min-height: 44px; margin: 0 !important; padding: 8px 0 !important; color: var(--metin) !important; }
.ayrinti button.label-wrap span { font-size: 20px !important; font-weight: 600 !important; color: var(--metin) !important; }
.ayrinti .block { padding: 8px 0 !important; }
.ayrinti .form, .ayrinti .block { border: 0 !important; background: none !important; box-shadow: none !important; }
.ayrinti label span, .ayrinti span[data-testid="block-info"] { font-size: 18px !important; }
.ayrinti .wrap label { min-height: 44px; }
.ayrinti .row, .ayrinti .row .form { gap: 32px !important; }
.ayrinti .tab-like-container { height: 44px !important; }
.ayrinti input[type="number"] { height: 100% !important; padding: 0 8px !important; font-size: 18px !important; }
.ayrinti .min_value, .ayrinti .max_value { font-size: 16px !important; color: var(--ikincil) !important; }
.ayrinti button.dugme { align-self: flex-start; }
.gradio-container .ayrinti-baslik { margin: 8px 0 4px; font-size: 20px; font-weight: 600; color: var(--metin); }
.gradio-container .ayrinti-notu { margin: 6px 0 12px; font-size: 18px; line-height: 1.45; color: var(--ikincil); }
.anahtar { display: flex; flex-wrap: wrap; gap: 4px 24px; margin: 4px 0 8px; }
.anahtar-oge { display: inline-flex; align-items: center; gap: 8px; font-size: 18px; font-weight: 600; color: var(--metin); }
.cizgi-ornegi { width: 34px; height: 10px; flex: none; }
.grafik-kaydir, .tablo-kaydir { overflow-x: auto; }
svg.grafik { display: block; width: 100%; height: auto; }
.g-izgara { stroke: var(--alan); stroke-width: 1; }
.g-eksen { font-size: 17px; fill: var(--ikincil); font-variant-numeric: tabular-nums; }
.g-hedef { fill: transparent; }
.g-imlec { stroke: var(--gecmis); stroke-width: 1.5; }
.g-ipucu { font-size: 17px; font-weight: 600; fill: var(--metin); font-variant-numeric: tabular-nums; }
.g-imlec, .g-ipucu { opacity: 0; pointer-events: none; }
.g-saat:hover .g-imlec, .g-saat:hover .g-ipucu { opacity: 1; }
.gradio-container table.tablo { width: 100%; border: 0 !important; border-collapse: collapse; margin: 8px 0 16px; font-size: 18px; color: var(--metin); font-variant-numeric: tabular-nums; }
.tablo thead, .tablo tbody, .tablo tr { border: 0 !important; background: none !important; }
.tablo caption { text-align: left; font-size: 20px; font-weight: 600; padding: 8px 0 6px; }
.tablo th, .tablo td { padding: 8px 10px !important; border: 0 !important; border-bottom: 1px solid var(--alan) !important; text-align: right !important; }
.tablo th { font-weight: 500 !important; color: var(--ikincil) !important; }
.tablo th:first-child, .tablo td:first-child { padding-left: 0 !important; text-align: left !important; font-weight: 600; }

/* Gradio @media içindeki seçicilere kendi önekini ekler; burada .gradio-container yazılmaz */
@media (max-width: 1179px) {
  .secimler { position: static !important; height: 52px; }
}
@media (max-width: 999px) {
  .bolum { height: auto !important; min-height: 0; }
  .bolum .yazi { height: auto; min-height: var(--yazi-boy); }
  .bolum .goruntu { flex: none !important; }
  .resim { flex: none !important; height: 380px; }
  .s-tahmin .resim { height: 340px; }
  .kapanis { height: auto; }
}
@media (max-width: 599px) {
  .sekmeler .tab-container { gap: 20px; }
  .sekmeler [role="tablist"] button { font-size: 18px !important; }
  .secimler { flex-wrap: wrap !important; height: auto; }
  .secimler .form { display: contents !important; }
  .secimler .hat { width: auto !important; min-width: 0 !important; flex: 1 1 0 !important; }
  .secimler .gun { width: 100% !important; min-width: 0 !important; order: 2; }
  .bolum .yazi { min-height: 176px; }
  .bolum .dugmeler { gap: 10px !important; }
  .dugmeler button.buyuk { padding: 0 10px !important; font-size: 16px !important; }
  .soru-kucuk { font-size: 20px !important; }
  .k2-satir { flex-wrap: wrap; }
  .tren-satiri { grid-template-columns: minmax(0, 1fr) auto; row-gap: 8px; }
  .tren-satiri .yol { grid-column: 1 / -1; grid-row: 2; }
  .kilavuz { display: none; }
  .resim-notu { margin-left: 0 !important; }
  .s-senaryo .resim { display: flex; flex-direction: column; height: 460px; gap: 20px; }
  .kalabalik { flex: 1 1 0; --tavan: 64px; }
  .kalabalik.tavanli { --tavan: 64px; }
  .saatler { font-size: 15px; }
  .saatler span:nth-child(2) { display: none; }
  .sagda .donem-yazi { left: min(calc(var(--x) + 12px), calc(100% - 190px)); }
  .solda .donem-yazi { right: min(calc(100% - var(--x) + 12px), calc(100% - 190px)); }
  .bloklar { flex: none; flex-direction: row; justify-content: flex-start; gap: 20px; padding: 0; }
  .blok { padding-left: 18px; }
  .blok-ad { font-size: 17px; }
  .s-dikkat .resim { height: 320px; --hedef-ara: 8px; }
  .hedef-gun { writing-mode: vertical-rl; font-size: 17px; }
  .pay { font-size: 17px; }
  .pay.ana { font-size: 24px; }
  .gun-adi { font-size: 15px; }
  .genis { display: none; }
  .dar { display: inline; }
  .ayrinti { padding: 4px 14px !important; }
  svg.grafik { min-width: 720px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; }
  .sahne.sonuc *, .yazi-ic.sonuc .cevap { animation: none !important; }
  .sahne.sonuc, .yazi-ic.sonuc { animation: belir .15s linear both !important; }
  button:active { transform: none !important; }
}
"""


# ---------------------------------------------------------------------------
# Gradio arayüzü
# ---------------------------------------------------------------------------

MODEL_SECENEKLERI = [(AD[k], k) for k in MODEL_SIRASI]


def _secimler(ornek, dugme=None):
    """Sekmenin kendi Hat ve Gün kutuları; dugme verilirse yanına sakin çalıştırma düğmesi."""
    with gr.Row(elem_classes=["secimler"]):
        hat = gr.Dropdown(HAT_SECENEKLERI, value=ornek[0], label="Hat", scale=0, min_width=150, elem_classes=["hat"])
        # Gradio varsayılanda ilk 100 seçeneği gösterir; bütün günler listede dursun
        gun = gr.Dropdown(GUN_SECENEKLERI, value=ornek[1], label="Gün", scale=0, min_width=320,
                          num_choices_shown=None, elem_classes=["gun"])
        calistir = gr.Button(dugme, scale=0, min_width=0, elem_classes=["dugme", "kucuk", "hesapla"]) if dugme else None
    return hat, gun, calistir


def _bolum(yazi, resim, dugmeler):
    """Her sekmede aynı iskelet: yazı, düğmeler, resim. dugmeler: (etiket, tür)."""
    with gr.Column(elem_classes=["bolum"]):
        yazi_ku = gr.HTML(yazi, elem_classes=["yazi"], apply_default_css=False)
        with gr.Row(elem_classes=["dugmeler"]):
            dugme_ku = [gr.Button(ad, variant=tur, scale=0, min_width=0, elem_classes=["dugme", "buyuk", "hesapla"])
                        for ad, tur in dugmeler]
        resim_ku = gr.HTML(resim, elem_classes=["goruntu"], apply_default_css=False)
    return yazi_ku, resim_ku, dugme_ku


with gr.Blocks(title="İstanbul Raylı Sistem Yolcu Tahmini") as demo:
    with gr.Tabs(elem_classes=["sekmeler"]):
        with gr.Tab("Tahmin", elem_classes=["sekme", "sekme-tahmin"]):
            t_hat, t_gun, t_dugme = _secimler(ORNEK, "Tahmin et")
            yazi, resim, ayrinti, _ = onceki_tahmin(*ORNEK)
            t_yazi, t_resim, (t_ornek,) = _bolum(yazi, resim, [("Hazır örnek", AMBER)])
            with gr.Accordion("Ayrıntılar: bütün modeller, 24 saatlik grafik ve tablolar", open=False, elem_classes=["ayrinti"]):
                t_modeller = gr.CheckboxGroup(MODEL_SECENEKLERI, value=MODEL_SIRASI, label="Grafikte görünen modeller")
                t_ayrinti = gr.HTML(ayrinti, apply_default_css=False)
                gr.HTML(_karne_html(), apply_default_css=False)

        with gr.Tab("Senaryo", elem_classes=["sekme", "sekme-senaryo"]):
            s_hat, s_gun, _ = _secimler(SENARYO_ORNEK)
            yazi, resim, ayrinti, *_ = onceki_senaryo(*SENARYO_ORNEK)
            s_yazi, s_resim, (s_tatil_btn, s_yagmur_btn) = _bolum(
                yazi, resim, [("1 · Tatil olsaydı", AMBER), ("2 · 10 mm yağsaydı", SAKIN)],
            )
            with gr.Accordion("Ayrıntılar: kendi senaryonu kur, üç modeli karşılaştır", open=False, elem_classes=["ayrinti"]):
                with gr.Row():
                    s_model = gr.Radio(MODEL_SECENEKLERI, value=ANA_MODEL if ANA_MODEL in MODEL else None, label="Model", scale=3)
                    s_tatil = gr.Checkbox(value=True, label="Bu gün resmi tatil olsun", scale=1)
                with gr.Row():
                    s_yagis = gr.Slider(minimum=0, maximum=15, value=0, step=0.5, label="Gün boyu yağış (mm/saat, 0 = değiştirme)")
                    s_sicaklik = gr.Slider(minimum=-15, maximum=15, value=0, step=1, label="Sıcaklık farkı (°C, 0 = değiştirme)")
                s_dugme = gr.Button("Senaryoyu çalıştır", elem_classes=["dugme", "kucuk", "hesapla"])
                s_tablo = gr.HTML(ayrinti, apply_default_css=False)

        with gr.Tab("Dikkat haritası", elem_classes=["sekme", "sekme-dikkat"]):
            d_hat, d_gun, d_dugme = _secimler(ORNEK, "Göster")
            yazi, resim, ayrinti, _ = onceki_dikkat(*ORNEK)
            d_yazi, d_resim, (d_ornek,) = _bolum(yazi, resim, [("Hazır örnek", AMBER)])
            with gr.Accordion("Ayrıntılar: saat saat dikkat haritası", open=False, elem_classes=["ayrinti"]):
                d_ayrinti = gr.HTML(ayrinti, apply_default_css=False)

    t_ciktilar = [t_yazi, t_resim, t_ayrinti, t_ornek]
    s_ciktilar = [s_yazi, s_resim, s_tablo, s_tatil_btn, s_yagmur_btn]
    s_ornek_ciktilar = [s_hat, s_gun, s_model, s_tatil, s_yagis, s_sicaklik, *s_ciktilar]
    d_ciktilar = [d_yazi, d_resim, d_ayrinti, d_ornek]

    # Bütün hesaplar tek sırada: geç kalan eski bir cevap yenisinin üstüne yazamaz
    SIRALI = {"show_progress": "hidden", "concurrency_id": "hesap", "concurrency_limit": 1}

    t_dugme.click(sekil_tahmin, [t_hat, t_gun, t_modeller], t_ciktilar, **SIRALI)
    t_ornek.click(ornek_tahmin, None, [t_hat, t_gun, t_modeller, *t_ciktilar], **SIRALI)
    t_modeller.input(ayrinti_tahmin, [t_hat, t_gun, t_modeller], t_ayrinti, **SIRALI)
    s_tatil_btn.click(ornek_senaryo_tatil, None, s_ornek_ciktilar, **SIRALI)
    s_yagmur_btn.click(ornek_senaryo_yagmur, None, s_ornek_ciktilar, **SIRALI)
    s_dugme.click(
        sekil_senaryo, [s_hat, s_gun, s_model, s_tatil, s_yagis, s_sicaklik], s_ciktilar, **SIRALI,
    ).then(None, None, None, js=YUKARI_KAYDIR)
    d_dugme.click(sekil_dikkat, [d_hat, d_gun], d_ciktilar, **SIRALI)
    d_ornek.click(ornek_dikkat, None, [d_hat, d_gun, *d_ciktilar], **SIRALI)

    # Seçim değişince yalnızca o sekme düğmeye basılmadan önceki haline döner
    for hat, gun, onceki, ciktilar in (
        (t_hat, t_gun, onceki_tahmin, t_ciktilar),
        (s_hat, s_gun, onceki_senaryo, s_ciktilar),
        (d_hat, d_gun, onceki_dikkat, d_ciktilar),
    ):
        for secici in (hat, gun):
            secici.input(onceki, [hat, gun], ciktilar, trigger_mode="always_last", **SIRALI)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=TEMA,
        css=CSS,
        js=JS,
        head=HEAD,
        footer_links=[],
    )
