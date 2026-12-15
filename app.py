"""Canlı demo: İstanbul raylı sistem saatlik yolcu tahmini.

Çalıştırma:  uv run python app.py   ->  http://127.0.0.1:7860
"""
from html import escape
import json
import os
import sys
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))
from modeller import MODELLER  # noqa: E402
from veri import BOLMELER, H, L, yukle  # noqa: E402

AD = {"transformer": "Transformer", "lstm": "LSTM Seq2Seq + dikkat", "mlp": "MLP"}
RENK = {"transformer": "#e76f51", "lstm": "#2a9d8f", "mlp": "#5b8def", "naif": "#8c96a3"}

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
# Sunum katmanı yardımcıları (tema, biçimlendirme, güvenli örnekler, grafik)
# ---------------------------------------------------------------------------

GUN_ADLARI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
AY_KISA = ["", "Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
_GUN_ZAMANLARI = [pd.Timestamp(g) for g in GUNLER]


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
VARSAYILAN_HAT = _gecerli_hat("MARMARAY")
VARSAYILAN_GUN = _en_yakin_gun("2024-04-10")
SENARYO_ORNEK_HAT = _gecerli_hat("M2")
SENARYO_ORNEK_GUN = _en_yakin_gun("2024-03-05")
VARSAYILAN_SENARYO_MODEL = "lstm" if "lstm" in MODEL else (MODEL_SIRASI[0] if MODEL_SIRASI else None)

RENK_ACIK = {
    "lstm": "#eef8f6",
    "transformer": "#fef4f0",
    "mlp": "#eff4fe",
}
METRIK_YOLU = KOK / "outputs/metrics.json"
MODEL_OLASI_NEDEN = {
    "lstm": (
        "Sırayı ve haftalık ritmi hatırlar; geçen haftayı zaten girdi alıp sadece "
        "düzeltmeyi öğrenir. Tatil/arife günlerinde en iyisi."
    ),
    "transformer": (
        "Tüm geçmişe aynı anda bakar; ancak bu veri boyutunda (≈1,5 yıl eğitim) "
        "LSTM'e göre biraz geride kaldı. Olası neden: sıra bilgisini kendi öğrenmesi gerekiyor."
    ),
    "mlp": (
        "Pencereyi düz bir vektör olarak görür, sıra yapısı yok. "
        "Olası neden: tatil gibi nadir günlerde zayıf ({tatil_wape})."
    ),
}

TAHMIN_SUTUNLARI = ["Kaynak", "Günlük toplam geçiş", "Gerçekten fark", "WAPE"]
DIKKAT_YORUM_NOTU = (
    "Model geçen haftanın aynı saatini zaten girdi olarak alır; bu yüzden dikkat "
    "onu kopyalamak yerine düzeltme için son günlere de bakar. "
    "Parlak = modelin o saate daha çok baktığı yer."
)


def _hesaplaniyor_html():
    return (
        '<div class="hesaplaniyor-durum" role="status" aria-live="polite">'
        '<span class="hesaplaniyor-nokta" aria-hidden="true"></span>'
        "<span>Hesaplanıyor...</span>"
        "</div>"
    )


def _kaydir_js(elem_id):
    return f"""() => {{
        requestAnimationFrame(() => {{
            setTimeout(() => {{
                const el = document.getElementById("{elem_id}");
                if (el) {{
                    el.scrollIntoView({{ behavior: "smooth", block: "start" }});
                }}
            }}, 60);
        }});
    }}"""

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 1.1,
    "savefig.facecolor": "#ffffff",
    "figure.max_open_warning": 60,
})


def _sayi_tr(deger):
    return f"{deger:,.0f}".replace(",", ".")


def _fark_sayi_tr(deger):
    if abs(deger) < 0.5:
        return "0"
    isaret = "+" if deger > 0 else "-"
    return f"{isaret}{_sayi_tr(abs(deger))}"


def _yuzde_tr(deger, isaretli=False, ondalik=1):
    metin = f"{abs(deger):.{ondalik}f}".replace(".", ",")
    if not isaretli:
        return f"%{metin}"
    esik = 0.5 * (10 ** (-ondalik))
    if abs(deger) < esik:
        return f"%{'0,' + '0' * ondalik}" if ondalik > 0 else "%0"
    isaret = "+" if deger > 0 else "-"
    return f"{isaret}%{metin}"


def _metrikleri_yukle():
    """outputs/metrics.json dosyasını çalışma zamanında okur ve segment metriklerini döndürür."""
    try:
        with METRIK_YOLU.open("r", encoding="utf-8") as f:
            ham = json.load(f)
    except Exception:
        return {}
    segment = ham.get("segment", {})
    sonuc = {}
    for k in MODEL_SIRASI:
        seg = segment.get(k, {})
        tumu = seg.get("Tümü", {}).get("ort")
        tatil = seg.get("Resmi tatil / arife", {}).get("ort")
        normal = seg.get("Normal iş günü", {}).get("ort")
        if tumu is not None and tatil is not None and normal is not None:
            sonuc[k] = {
                "tumu": float(tumu) * 100.0,
                "tatil": float(tatil) * 100.0,
                "normal": float(normal) * 100.0,
            }
    return sonuc


def _model_karnesi_html(secili_model):
    metrikler = _metrikleri_yukle()
    if not metrikler:
        return _hata_html("Model karnesi okunamadı", "outputs/metrics.json dosyası bulunamadı veya okunamadı.")

    sirali = sorted(metrikler.keys(), key=lambda k: metrikler[k]["tumu"])
    sira_no = {k: i + 1 for i, k in enumerate(sirali)}
    toplam_model = len(sirali)

    kartlar = []
    for k in MODEL_SIRASI:
        if k not in metrikler:
            continue
        m = metrikler[k]
        secili = k == secili_model
        sinif = "karne-kart secili" if secili else "karne-kart"
        renk = RENK[k]
        acik_renk = RENK_ACIK.get(k, "#eef4fa")
        tatil_tr = _yuzde_tr(m["tatil"], ondalik=1)
        neden = MODEL_OLASI_NEDEN[k].format(tatil_wape=tatil_tr)
        secili_rozet = '<span class="karne-secili-rozet">Seçili</span>' if secili else ""
        kartlar.append(
            f'<div class="{sinif}" style="--model-renk: {renk}; --model-acik: {acik_renk};">'
            '<div class="karne-ust">'
            f'<span class="karne-ad"><span class="karne-nokta"></span>{escape(AD[k])}</span>'
            '<span class="karne-rozetler">'
            f"{secili_rozet}"
            f'<span class="karne-sira">{sira_no[k]}/{toplam_model}</span>'
            "</span>"
            "</div>"
            '<div class="karne-metrikler">'
            '<div class="karne-metrik">'
            '<div class="karne-m-etiket">Test hatası (WAPE)</div>'
            f'<div class="karne-m-deger ana">{_yuzde_tr(m["tumu"], ondalik=2)}</div>'
            "</div>"
            '<div class="karne-metrik">'
            '<div class="karne-m-etiket">Tatil/arife hatası</div>'
            f'<div class="karne-m-deger">{tatil_tr}</div>'
            "</div>"
            '<div class="karne-metrik">'
            '<div class="karne-m-etiket">Normal iş günü hatası</div>'
            f'<div class="karne-m-deger">{_yuzde_tr(m["normal"], ondalik=1)}</div>'
            "</div>"
            "</div>"
            f'<div class="karne-neden">{escape(neden)}</div>'
            "</div>"
        )

    return (
        '<div class="karne-kapsayici">'
        '<div class="karne-izgara">'
        f'{"".join(kartlar)}'
        "</div>"
        '<div class="karne-not">WAPE: küçük = iyi. Kaynak: 2024-01 → 07 test dönemi.</div>'
        "</div>"
    )


def _lstm_tatil_hatasi_metni():
    metrikler = _metrikleri_yukle()
    if "lstm" in metrikler:
        return _yuzde_tr(metrikler["lstm"]["tatil"], ondalik=1)
    return "%19,6"


def _gun_etiketi(ts):
    return GUN_ADLARI[ts.day_of_week]


def _tarih_kisa(ts):
    return f"{ts.day:02d} {AY_KISA[ts.month]}"


def _binlik_eksen(deger, _pos):
    return _sayi_tr(deger)


def _hata_html(baslik, mesaj):
    return (
        '<div class="hata-kutu" role="alert">'
        f'<div class="hata-baslik">{escape(baslik)}</div>'
        f'<div class="hata-metin">{escape(mesaj)}</div>'
        "</div>"
    )


def _dogrula_hat_gun(hat, gun):
    if not hat or hat not in V.hatlar:
        return None, None, "Geçerli bir raylı sistem hattı seçin."
    if not gun:
        return None, None, "Geçerli bir tahmin günü seçin."
    try:
        ts = pd.Timestamp(gun)
    except Exception:
        return None, None, f"Geçersiz tarih biçimi: {gun}"
    if gun not in GUNLER or ts not in V.zaman:
        return None, None, f"Seçilen gün ({gun}) eksiksiz test aralığında bulunmuyor."
    hat_i = V.hatlar.index(hat)
    t = V.zaman.get_loc(ts)
    if t - L < 0 or t + H > len(V.zaman):
        return None, None, "Seçilen tarih için 7 günlük geçmiş veya 24 saatlik gelecek verisi yetersiz."
    return hat_i, t, None


def _gun_nitelikleri(t):
    etiketler = []
    if "resmi_tatil" in OZ and V.x[t, OZ["resmi_tatil"]] > 0.5:
        etiketler.append("Resmi tatil")
    if "arife" in OZ and V.x[t, OZ["arife"]] > 0.5:
        etiketler.append("Arife")
    if "okul_tatili" in OZ and V.x[t, OZ["okul_tatili"]] > 0.5:
        etiketler.append("Okul tatili")
    return etiketler


def _eksen_temizle(ax):
    for kenar in ("top", "right"):
        ax.spines[kenar].set_visible(False)
    for kenar in ("left", "bottom"):
        ax.spines[kenar].set_color("#cbd5e1")
        ax.spines[kenar].set_linewidth(1.1)
    ax.tick_params(colors="#0f172a", labelsize=11.5, length=4, width=1.0)


def _tahmin_kartlari_html(hat, gun, ts, gercek_top, naif_top, naif_wape, sonuclar, nitelikler):
    nitelik_rozet = "".join(
        f'<span class="mini-rozet">{escape(et)}</span>' for et in nitelikler
    )
    gun_alt = f"{escape(gun)} • {escape(_gun_etiketi(ts))} {nitelik_rozet}".strip()
    naif_fark = _fark_sayi_tr(naif_top - gercek_top)

    if sonuclar:
        en_iyi = min(sonuclar, key=lambda r: r["wape"])
        fark_puan = naif_wape - en_iyi["wape"]
        if fark_puan > 0.05:
            kiyas = f"Tabana göre {fark_puan:.1f} puan daha düşük hata".replace(".", ",")
        elif fark_puan < -0.05:
            kiyas = f"Tabana göre {abs(fark_puan):.1f} puan daha yüksek hata".replace(".", ",")
        else:
            kiyas = "Taban ile aynı hata düzeyinde"
        en_iyi_renk = RENK[en_iyi["kod"]]
        en_iyi_kart = (
            f'<div class="kpi-kart" style="--vurgu: {en_iyi_renk};">'
            '<div class="kpi-etiket">En İyi Modelin Hatası (WAPE)</div>'
            f'<div class="kpi-deger" style="color: {en_iyi_renk};">{_yuzde_tr(en_iyi["wape"])}</div>'
            f'<div class="kpi-alt"><strong>{escape(en_iyi["ad"])}</strong> · {escape(kiyas)}</div>'
            "</div>"
        )
    else:
        en_iyi_kart = (
            '<div class="kpi-kart" style="--vurgu: #64748b;">'
            '<div class="kpi-etiket">En İyi Modelin Hatası (WAPE)</div>'
            '<div class="kpi-deger" style="color: #64748b;">—</div>'
            '<div class="kpi-alt">Karşılaştırma için yukarıdan en az bir model seçin.</div>'
            "</div>"
        )

    return (
        '<div class="kpi-izgara">'
        '<div class="kpi-kart" style="--vurgu: #0f172a;">'
        '<div class="kpi-etiket">Gerçek Günlük Toplam</div>'
        f'<div class="kpi-deger">{_sayi_tr(gercek_top)}<span class="kpi-birim"> geçiş</span></div>'
        f'<div class="kpi-alt"><strong>{escape(hat)}</strong> · {gun_alt}</div>'
        "</div>"
        f'<div class="kpi-kart" style="--vurgu: {RENK["naif"]};">'
        '<div class="kpi-etiket">Taban Hatası (WAPE)</div>'
        f'<div class="kpi-deger" style="color: #475569;">{_yuzde_tr(naif_wape)}</div>'
        f'<div class="kpi-alt">Geçen hafta aynı gün: {_sayi_tr(naif_top)} ({naif_fark})</div>'
        "</div>"
        f"{en_iyi_kart}"
        "</div>"
    )


def sekil_tahmin(hat, gun, secilen):
    bos_tablo = pd.DataFrame(columns=TAHMIN_SUTUNLARI)
    hat_i, t, hata = _dogrula_hat_gun(hat, gun)
    if hata:
        return _hata_html("Tahmin oluşturulamadı", hata), None, bos_tablo

    try:
        y = np.nan_to_num(V.y[:, hat_i])
        zg = V.zaman[t - 72:t]
        zf = V.zaman[t:t + H]
        gercek = y[t:t + H]
        naif = y[t - 168:t - 168 + H]
        naif_wape = wape(naif, gercek)
        ts = V.zaman[t]

        secilen_liste = [k for k in (secilen or []) if k in MODEL]
        sonuclar = []
        for k in secilen_liste:
            p = tahmin(k, hat_i, t)
            sonuclar.append({
                "kod": k,
                "ad": AD[k],
                "tahmin": p,
                "toplam": float(p.sum()),
                "wape": float(wape(p, gercek)),
            })

        fig, ax = plt.subplots(figsize=(12.2, 4.15), dpi=160)

        x_bas = zg[0]
        x_son = zf[-1] + pd.Timedelta(hours=1)
        ax.axvspan(zf[0], x_son, color="#eef4fa", alpha=0.85, zorder=0)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.9, zorder=1)
        ax.grid(axis="x", color="#edf2f7", linewidth=0.7, zorder=1)

        ax.plot(zg, y[t - 72:t], color="#64748b", lw=2.0, alpha=0.95, zorder=2,
                label="Geçmiş (son 72 sa)")
        ax.plot(zf, naif, color=RENK["naif"], ls="--", lw=2.5, zorder=3,
                label="Geçen hafta tabanı")
        for s_item in sonuclar:
            ax.plot(zf, s_item["tahmin"], color=RENK[s_item["kod"]], lw=2.8, zorder=4,
                    label=s_item["ad"])
        ax.plot(zf, gercek, color="#0f172a", lw=3.2, zorder=5,
                label="Gerçek (test günü)")

        y_degerler = [y[t - 72:t].max(), gercek.max(), naif.max()] + [
            r["tahmin"].max() for r in sonuclar
        ]
        y_ust = max(max(y_degerler), 1.0) * 1.18
        ax.set_ylim(0, y_ust)
        ax.yaxis.set_major_formatter(FuncFormatter(_binlik_eksen))

        ax.axvline(ts, color="#334155", ls=":", lw=1.9, zorder=6)
        ax.annotate(
            "Tahmin başlangıcı",
            xy=(ts, y_ust * 0.94),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.96),
            zorder=7,
        )

        ax.set_xlim(x_bas, x_son)
        x_ticks = pd.date_range(x_bas, x_son, freq="12h")
        x_labels = [
            f"{tk.strftime('%H:%M')}\n{_tarih_kisa(tk)}" if tk.hour == 0 else tk.strftime("%H:%M")
            for tk in x_ticks
        ]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontsize=11.5, color="#0f172a")

        ax.set_ylabel("Saatlik turnike geçişi", fontsize=13, fontweight="bold",
                      color="#0f172a", labelpad=10)
        ax.set_xlabel("Tarih ve saat", fontsize=12.5, fontweight="bold",
                      color="#1e293b", labelpad=8)
        _eksen_temizle(ax)

        n_seri = len(sonuclar) + 3
        n_sutun = min(6, max(1, n_seri))
        baslik_pad = 34 if n_seri <= 6 else 50
        ax.set_title(
            f"{hat} — {gun} ({_gun_etiketi(ts)}) | 24 Saatlik Yolcu Tahmini",
            loc="left",
            fontsize=15.5,
            fontweight="bold",
            color="#0f172a",
            pad=baslik_pad,
        )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=n_sutun,
            frameon=False,
            fontsize=11.0,
            columnspacing=1.2,
            handlelength=2.1,
            borderaxespad=0.0,
        )
        fig.tight_layout()

        gercek_top = float(gercek.sum())
        naif_top = float(naif.sum())
        satirlar = [
            ["Gerçek (test günü)", _sayi_tr(gercek_top), "—", "—"],
            [
                "Geçen hafta aynı gün (taban)",
                _sayi_tr(naif_top),
                _fark_sayi_tr(naif_top - gercek_top),
                _yuzde_tr(naif_wape),
            ],
        ]
        for r in sorted(sonuclar, key=lambda x: x["wape"]):
            satirlar.append([
                r["ad"],
                _sayi_tr(r["toplam"]),
                _fark_sayi_tr(r["toplam"] - gercek_top),
                _yuzde_tr(r["wape"]),
            ])

        kartlar = _tahmin_kartlari_html(
            hat, gun, ts, gercek_top, naif_top, naif_wape, sonuclar, _gun_nitelikleri(t)
        )
        return kartlar, fig, pd.DataFrame(satirlar, columns=TAHMIN_SUTUNLARI)
    except Exception as exc:
        return _hata_html("Beklenmeyen bir hata oluştu", str(exc)), None, bos_tablo


def _senaryo_yorum_metni(p0, p1, fark_yuzde, tatil, yagis_mm, sicaklik_fark, zaten_tatil):
    degisenler = []
    if tatil:
        degisenler.append("tatil")
    if yagis_mm > 0:
        degisenler.append("yağış")
    if sicaklik_fark != 0:
        degisenler.append("sıcaklık")

    if not degisenler:
        return "Herhangi bir koşul değiştirilmediği için tahmin gerçek koşullarla aynı kalıyor."

    if degisenler == ["tatil"] and zaten_tatil:
        return "Seçilen gün gerçekte de resmi tatil olduğu için tatil seçeneği ek bir değişim üretmiyor."

    sabah0, sabah1 = float(p0[7:10].sum()), float(p1[7:10].sum())
    sabah_fark = 100.0 * (sabah1 - sabah0) / max(sabah0, 1.0)
    ogle0, ogle1 = float(p0[12:17].sum()), float(p1[12:17].sum())
    ogle_fark = 100.0 * (ogle1 - ogle0) / max(ogle0, 1.0)

    fark_dizi = p1 - p0
    en_dusuk_saat = int(np.argmin(fark_dizi))
    en_yuksek_saat = int(np.argmax(fark_dizi))

    # Tatil senaryosunda sabah işe gidiş zirvesindeki belirgin değişimi öne çıkar
    if tatil and not zaten_tatil and sabah_fark <= -10.0:
        if fark_yuzde <= -1.5:
            return (
                f"Tatil seçilince sabah işe gidiş zirvesi (07:00–09:00) {_yuzde_tr(abs(sabah_fark))} eriyor "
                f"ve günlük toplam yolcu tahmini {_yuzde_tr(abs(fark_yuzde))} azalıyor."
            )
        if fark_yuzde >= 1.5:
            return (
                f"Tatil seçilince sabah işe gidiş zirvesi (07:00–09:00) {_yuzde_tr(abs(sabah_fark))} eriyor, "
                f"ancak günün diğer saatlerindeki yükselişle günlük toplam {_yuzde_tr(fark_yuzde)} artıyor."
            )
        if ogle_fark >= 5.0:
            return (
                f"Tatil seçilince sabah işe gidiş zirvesi (07:00–09:00) {_yuzde_tr(abs(sabah_fark))} eriyor; "
                f"öğlen saatlerindeki artış ({_yuzde_tr(ogle_fark, isaretli=True)}) nedeniyle günlük toplam "
                f"neredeyse sabit ({_yuzde_tr(fark_yuzde, isaretli=True)}) kalıyor."
            )
        return (
            f"Tatil seçilince sabah işe gidiş zirvesi (07:00–09:00) {_yuzde_tr(abs(sabah_fark))} eriyor; "
            f"günlük toplam değişim {_yuzde_tr(fark_yuzde, isaretli=True)} düzeyinde kalıyor."
        )

    if degisenler == ["yağış"]:
        yagis_tr = f"{yagis_mm:.1f}".replace(".", ",")
        ozne = f"Saatlik {yagis_tr} mm yağış eklendiğinde"
    elif degisenler == ["sıcaklık"]:
        if sicaklik_fark < 0:
            ozne = f"Sıcaklık {abs(sicaklik_fark):.0f} °C düşürüldüğünde"
        else:
            ozne = f"Sıcaklık {sicaklik_fark:.0f} °C artırıldığında"
    elif degisenler == ["tatil"]:
        ozne = "Resmi tatil açıldığında"
    else:
        ozne = "Seçilen senaryo koşulları uygulandığında"

    if fark_yuzde <= -0.5:
        return (
            f"{ozne} günlük toplam yolcu tahmini {_yuzde_tr(abs(fark_yuzde))} azalıyor; "
            f"en belirgin düşüş {en_dusuk_saat:02d}:00 civarında görülüyor."
        )
    if fark_yuzde >= 0.5:
        return (
            f"{ozne} günlük toplam yolcu tahmini {_yuzde_tr(fark_yuzde)} artıyor; "
            f"en belirgin yükseliş {en_yuksek_saat:02d}:00 civarında görülüyor."
        )
    return (
        f"{ozne} günlük toplam yolcu tahmini neredeyse değişmiyor "
        f"({_yuzde_tr(fark_yuzde, isaretli=True)})."
    )


def _senaryo_uc_model_hesapla(hat_i, t, x, secili_model=None, secili_p0=None, secili_p1=None):
    """Aynı senaryo için tüm yüklü modellerin günlük toplam ve sabah zirvesi (07–09) değişimlerini hesaplar."""
    satirlar = []
    for k in MODEL_SIRASI:
        if k == secili_model and secili_p0 is not None and secili_p1 is not None:
            p0_k, p1_k = secili_p0, secili_p1
        else:
            p0_k, p1_k = tahmin(k, hat_i, t), tahmin(k, hat_i, t, x)
        gunluk_fark = 100.0 * (float(p1_k.sum()) - float(p0_k.sum())) / max(float(p0_k.sum()), 1.0)
        sabah0 = float(p0_k[7:10].sum())
        sabah1 = float(p1_k[7:10].sum())
        sabah_fark = 100.0 * (sabah1 - sabah0) / max(sabah0, 1.0)
        satirlar.append({
            "kod": k,
            "ad": AD[k],
            "gunluk_fark": gunluk_fark,
            "sabah_fark": sabah_fark,
        })
    return satirlar


def _uc_model_yorum(satirlar):
    if len(satirlar) < 2:
        return False, "Karşılaştırma için birden fazla model gereklidir."
    degerler = [r["gunluk_fark"] for r in satirlar]
    fark_aralik = max(degerler) - min(degerler)
    if fark_aralik > 10.0:
        en_az = min(satirlar, key=lambda r: abs(r["gunluk_fark"]))
        en_cok = max(satirlar, key=lambda r: abs(r["gunluk_fark"]))
        lstm_tatil = _lstm_tatil_hatasi_metni()
        return True, (
            f"Modeller bu senaryoda anlaşmıyor: en az tepki veren {en_az['ad']} "
            f"({_yuzde_tr(en_az['gunluk_fark'], isaretli=True)}), "
            f"en çok tepki veren {en_cok['ad']} "
            f"({_yuzde_tr(en_cok['gunluk_fark'], isaretli=True)}). "
            f"Tatil/arife günlerinde en güvenilir model LSTM ({lstm_tatil} hata)."
        )
    return False, "Üç model bu senaryoda benzer tepki veriyor."


def _uc_model_tablo_html(secili_model, satirlar):
    if not satirlar:
        return ""

    def _hucre_sinif(val):
        if val >= 1.0:
            return "uc-deger yuzde-artis"
        if val <= -1.0:
            return "uc-deger yuzde-azalis"
        return "uc-deger yuzde-notr"

    govde = []
    for r in satirlar:
        k = r["kod"]
        secili = k == secili_model
        tr_sinif = "uc-satir secili-satir" if secili else "uc-satir"
        renk = RENK[k]
        acik = RENK_ACIK.get(k, "#eef4fa")
        rozet = '<span class="uc-secili-rozet">Seçili</span>' if secili else ""
        govde.append(
            f'<tr class="{tr_sinif}" style="--model-renk: {renk}; --model-acik: {acik};">'
            '<td class="uc-model-ad">'
            '<div class="uc-model-ad-ic">'
            f'<span class="uc-nokta" style="background: {renk};"></span>'
            f'<span>{escape(r["ad"])}</span>{rozet}'
            "</div>"
            "</td>"
            f'<td class="{_hucre_sinif(r["gunluk_fark"])}">{_yuzde_tr(r["gunluk_fark"], isaretli=True)}</td>'
            f'<td class="{_hucre_sinif(r["sabah_fark"])}">{_yuzde_tr(r["sabah_fark"], isaretli=True)}</td>'
            "</tr>"
        )

    anlasmazlik, yorum_metni = _uc_model_yorum(satirlar)
    yorum_sinif = "uc-model-yorum uyari" if anlasmazlik else "uc-model-yorum uyum"

    return (
        '<div class="uc-model-kart">'
        '<div class="uc-model-ust">'
        '<span class="uc-model-baslik">Üç model aynı senaryoda</span>'
        '<span class="uc-model-alt">Aynı hat, gün ve senaryo koşulları</span>'
        "</div>"
        '<table class="uc-model-tablo">'
        "<thead><tr>"
        "<th>Model</th>"
        '<th class="sayi-sutun">Günlük toplam değişim (%)</th>'
        '<th class="sayi-sutun">Sabah zirvesi 07–09 değişim (%)</th>'
        "</tr></thead>"
        f'<tbody>{"".join(govde)}</tbody>'
        "</table>"
        f'<div class="{yorum_sinif}">{escape(yorum_metni)}</div>'
        "</div>"
    )


def _senaryo_ozet_html(
    hat, gun, ts, model, p0, p1, fark_yuzde, tatil, yagis_mm, sicaklik_fark, zaten_tatil,
    uc_model_satirlar=None,
):
    p0_top, p1_top = float(p0.sum()), float(p1.sum())
    sabah0, sabah1 = float(p0[7:10].sum()), float(p1[7:10].sum())
    sabah_fark = 100.0 * (sabah1 - sabah0) / max(sabah0, 1.0)
    ogle0, ogle1 = float(p0[12:17].sum()), float(p1[12:17].sum())
    ogle_fark = 100.0 * (ogle1 - ogle0) / max(ogle0, 1.0)

    metrikler = [
        {"ad": "Günlük toplam", "once": p0_top, "sonra": p1_top, "yuzde": fark_yuzde},
        {"ad": "Sabah zirvesi (07–09)", "once": sabah0, "sonra": sabah1, "yuzde": sabah_fark},
        {"ad": "Öğlen (12–16)", "once": ogle0, "sonra": ogle1, "yuzde": ogle_fark},
    ]

    en_buyuk_mutlak = max(abs(m["yuzde"]) for m in metrikler)
    vurgu_var = en_buyuk_mutlak >= 0.05
    vurgu_i = max(range(len(metrikler)), key=lambda i: abs(metrikler[i]["yuzde"])) if vurgu_var else 0
    kolon_stili = " ".join("1.35fr" if i == vurgu_i else "1fr" for i in range(len(metrikler)))

    metrik_kartlari = []
    for i, m in enumerate(metrikler):
        yz = m["yuzde"]
        fark_sayi = m["sonra"] - m["once"]
        ok = "▲ " if yz > 0.05 else ("▼ " if yz < -0.05 else "")
        if i == vurgu_i and vurgu_var:
            if yz > 0.05:
                kart_sinif = "senaryo-metrik vurgulu vurgulu-artis"
            elif yz < -0.05:
                kart_sinif = "senaryo-metrik vurgulu vurgulu-azalis"
            else:
                kart_sinif = "senaryo-metrik vurgulu vurgulu-notr"
            metrik_kartlari.append(
                f'<div class="{kart_sinif}">'
                f'<div class="metrik-baslik"><span>{escape(m["ad"])}</span>'
                '<span class="etki-etiket">En büyük etki</span></div>'
                f'<div class="metrik-yuzde">{ok}{_yuzde_tr(yz, isaretli=True)}</div>'
                f'<div class="metrik-aralik">{_sayi_tr(m["once"])} → {_sayi_tr(m["sonra"])}'
                f' <span class="metrik-fark">({_fark_sayi_tr(fark_sayi)})</span></div>'
                "</div>"
            )
        else:
            if yz >= 1.0:
                yz_sinif = "yuzde-artis"
            elif yz <= -1.0:
                yz_sinif = "yuzde-azalis"
            else:
                yz_sinif = "yuzde-notr"
            metrik_kartlari.append(
                '<div class="senaryo-metrik kucuk">'
                f'<div class="metrik-baslik"><span>{escape(m["ad"])}</span></div>'
                f'<div class="metrik-yuzde {yz_sinif}">{ok}{_yuzde_tr(yz, isaretli=True)}</div>'
                f'<div class="metrik-aralik">{_sayi_tr(m["once"])} → {_sayi_tr(m["sonra"])}</div>'
                "</div>"
            )

    kosullar = []
    if tatil:
        kosullar.append("Resmi tatil: Açık")
    if yagis_mm > 0:
        kosullar.append(f"Yağış: {yagis_mm:.1f} mm/sa".replace(".", ","))
    if sicaklik_fark != 0:
        kosullar.append(f"Sıcaklık: {sicaklik_fark:+.0f} °C")
    if not kosullar:
        kosullar.append("Gerçek koşullar (değişiklik yok)")

    kosul_html = "".join(f'<span class="senaryo-etiket">{escape(k)}</span>' for k in kosullar)
    yorum = _senaryo_yorum_metni(p0, p1, fark_yuzde, tatil, yagis_mm, sicaklik_fark, zaten_tatil)
    tablo_html = _uc_model_tablo_html(model, uc_model_satirlar or [])

    return (
        '<div class="senaryo-sonuc-kapsayici">'
        '<div class="senaryo-kart">'
        '<div class="senaryo-ust">'
        f'<span class="model-hap" style="background: {RENK[model]};">{escape(AD[model])}</span>'
        f'<span class="senaryo-tarih">{escape(hat)} · {escape(gun)} ({escape(_gun_etiketi(ts))})</span>'
        f'<div class="senaryo-kosullar">{kosul_html}</div>'
        "</div>"
        f'<div class="senaryo-metrik-izgara" style="grid-template-columns: {kolon_stili};">'
        f'{"".join(metrik_kartlari)}'
        "</div>"
        f'<div class="senaryo-yorum"><strong>Özet yorum:</strong> {escape(yorum)}</div>'
        "</div>"
        f"{tablo_html}"
        "</div>"
    )


def sekil_senaryo(hat, gun, model, tatil, yagis_mm, sicaklik_fark):
    hat_i, t, hata = _dogrula_hat_gun(hat, gun)
    if hata:
        return _hata_html("Senaryo çalıştırılamadı", hata), None
    if not model or model not in MODEL:
        return _hata_html("Model bulunamadı", "Lütfen yüklü modellerden birini seçin."), None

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
        uc_model_satirlar = _senaryo_uc_model_hesapla(
            hat_i, t, x, secili_model=model, secili_p0=p0, secili_p1=p1
        )
        ts = V.zaman[t]
        fark = 100 * (p1.sum() - p0.sum()) / max(p0.sum(), 1)

        fig, ax = plt.subplots(figsize=(12.2, 3.95), dpi=160)
        ax.axvspan(7, 9, color="#f59e0b", alpha=0.14, zorder=1, label="Sabah zirvesi (07–09)")
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.9, zorder=1)
        ax.grid(axis="x", color="#edf2f7", linewidth=0.7, zorder=1)

        saatler = np.arange(H)
        ax.plot(saatler, p0, color="#64748b", ls="--", lw=2.6, zorder=3,
                label="Gerçek koşullarla tahmin (önce)")
        ax.plot(saatler, p1, color=RENK[model], lw=3.0, zorder=4,
                label="Senaryo tahmini (sonra)")
        ax.fill_between(saatler, p0, p1, color=RENK[model], alpha=0.18, zorder=2)

        y_ust = max(float(p0.max()), float(p1.max()), 1.0) * 1.22
        ax.set_ylim(0, y_ust)
        ax.set_xlim(0, H - 1)
        ax.yaxis.set_major_formatter(FuncFormatter(_binlik_eksen))

        ax.text(
            8.0,
            y_ust * 0.965,
            "Sabah zirvesi (07–09)",
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="#92400e",
            bbox=dict(
                boxstyle="round,pad=0.26",
                facecolor="#fffbeb",
                edgecolor="#f59e0b",
                alpha=0.94,
            ),
            zorder=6,
        )

        saat_isaret = [0, 3, 6, 9, 12, 15, 18, 21, 23]
        ax.set_xticks(saat_isaret)
        ax.set_xticklabels([f"{sa:02d}:00" for sa in saat_isaret], fontsize=11.5, color="#0f172a")

        ax.set_ylabel("Saatlik turnike geçişi", fontsize=13, fontweight="bold",
                      color="#0f172a", labelpad=10)
        ax.set_xlabel("Günün saati", fontsize=12.5, fontweight="bold",
                      color="#1e293b", labelpad=8)
        _eksen_temizle(ax)

        ax.set_title(
            f"{hat} — {gun} ({_gun_etiketi(ts)}) | {AD[model]} Senaryo Karşılaştırması",
            loc="left",
            fontsize=15.5,
            fontweight="bold",
            color="#0f172a",
            pad=34,
        )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=3,
            frameon=False,
            fontsize=11.5,
            columnspacing=1.6,
            handlelength=2.4,
            borderaxespad=0.0,
        )
        fig.tight_layout()

        ozet = _senaryo_ozet_html(
            hat, gun, ts, model, p0, p1, float(fark),
            tatil, yagis_mm, sicaklik_fark, zaten_tatil,
            uc_model_satirlar=uc_model_satirlar,
        )
        return ozet, fig
    except Exception as exc:
        return _hata_html("Senaryo hesaplanırken hata oluştu", str(exc)), None


def sekil_dikkat(hat, gun):
    if "lstm" not in MODEL:
        return _hata_html(
            "LSTM modeli yüklü değil",
            "Dikkat haritası yalnızca LSTM Seq2Seq + dikkat modeli mevcut olduğunda üretilebilir.",
        ), None
    hat_i, t, hata = _dogrula_hat_gun(hat, gun)
    if hata:
        return _hata_html("Dikkat haritası oluşturulamadı", hata), None

    try:
        b, _ = girdi(hat_i, t)
        with torch.no_grad():
            MODEL["lstm"](b)
        a = MODEL["lstm"].son_dikkat[0].numpy()  # (H, L)
        ts = V.zaman[t]

        fig, ax = plt.subplots(figsize=(12.2, 3.85), dpi=160)
        im = ax.imshow(
            a,
            aspect="auto",
            cmap="magma",
            extent=[-L, 0, H - 0.5, -0.5],
            interpolation="nearest",
        )

        for d in range(-L, 1, 24):
            if d in (-L, 0):
                continue
            ax.axvline(d, color="#ffffff", lw=1.1, ls="--", alpha=0.8)

        x_ticks = list(range(-L, 1, 24))
        x_labels = [
            "0 sa\n(tahmin)" if d == 0 else f"{d} sa\n({abs(d) // 24} gün)"
            for d in x_ticks
        ]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontsize=11.5, color="#0f172a")
        ax.set_xlabel("Kaç saat önce (-168 = 1 hafta önce)", fontsize=13, fontweight="bold",
                      color="#0f172a", labelpad=8)

        y_ticks = [0, 3, 6, 9, 12, 15, 18, 21, 23]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{sa:02d}:00" for sa in y_ticks], fontsize=11.5, color="#0f172a")
        ax.set_ylabel("Tahmin edilen saat", fontsize=13, fontweight="bold",
                      color="#0f172a", labelpad=8)

        ax.tick_params(colors="#0f172a", length=4, width=1.0)
        for kenar in ax.spines.values():
            kenar.set_color("#cbd5e1")
            kenar.set_linewidth(1.1)

        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
        cbar.set_label("Dikkat ağırlığı (parlak = yüksek)", fontsize=12, fontweight="bold",
                       color="#0f172a", labelpad=10)
        cbar.ax.tick_params(labelsize=11, colors="#0f172a")

        ax.set_title(
            f"{hat} — {gun} ({_gun_etiketi(ts)}) | LSTM Dikkat Haritası",
            loc="left",
            fontsize=15.5,
            fontweight="bold",
            color="#0f172a",
            pad=12,
        )
        fig.tight_layout()
        return "", fig
    except Exception as exc:
        return _hata_html("Dikkat haritası çizilirken hata oluştu", str(exc)), None


# ---------------------------------------------------------------------------
# Hazır örnek fonksiyonları (canlı sunum için tek tıkla)
# ---------------------------------------------------------------------------

def ornek_tahmin_bayram():
    h = _gecerli_hat("MARMARAY")
    g = _en_yakin_gun("2024-04-10")
    s = list(MODEL_SIRASI)
    kart, fig, tablo = sekil_tahmin(h, g, s)
    return h, g, s, kart, fig, tablo


def _ornek_senaryo_calistir(tatil, yagis_mm, sicaklik_fark):
    h = SENARYO_ORNEK_HAT
    g = SENARYO_ORNEK_GUN
    m = VARSAYILAN_SENARYO_MODEL
    ozet, fig = sekil_senaryo(h, g, m, tatil, yagis_mm, sicaklik_fark)
    karne = _model_karnesi_html(m)
    return h, g, m, tatil, yagis_mm, sicaklik_fark, karne, ozet, fig


def ornek_senaryo_tatil():
    return _ornek_senaryo_calistir(True, 0.0, 0)


def ornek_senaryo_yagmur():
    return _ornek_senaryo_calistir(False, 10.0, 0)


def ornek_senaryo_tatil_yagmur():
    return _ornek_senaryo_calistir(True, 10.0, 0)


def ornek_dikkat_bayram():
    h = _gecerli_hat("MARMARAY")
    g = _en_yakin_gun("2024-04-10")
    durum, fig = sekil_dikkat(h, g)
    return h, g, durum, fig


def _ilk_yukleme():
    h = VARSAYILAN_HAT
    g = VARSAYILAN_GUN
    s = list(MODEL_SIRASI)
    m = VARSAYILAN_SENARYO_MODEL
    t_kart, t_fig, t_df = sekil_tahmin(h, g, s)
    s_kart, s_fig = sekil_senaryo(SENARYO_ORNEK_HAT, SENARYO_ORNEK_GUN, m, True, 0.0, 0)
    d_durum, d_fig = sekil_dikkat(h, g)
    return t_kart, t_fig, t_df, s_kart, s_fig, d_durum, d_fig


def _hepsini_yukle(hat, gun, secilen, model, tatil, yagis_mm, sicaklik_fark):
    t_kart, t_fig, t_df = sekil_tahmin(hat, gun, secilen)
    s_kart, s_fig = sekil_senaryo(hat, gun, model, tatil, yagis_mm, sicaklik_fark)
    d_durum, d_fig = sekil_dikkat(hat, gun)
    return t_kart, t_fig, t_df, s_kart, s_fig, d_durum, d_fig


# ---------------------------------------------------------------------------
# Kilitli Açık Tema, Dark-Mod Koruması ve Projeksiyon Odaklı CSS
# ---------------------------------------------------------------------------

RAY_LACIVERT = gr.themes.Color(
    c50="#f0f4f8",
    c100="#d9e2ec",
    c200="#bcccdc",
    c300="#9fb3c8",
    c400="#627d98",
    c500="#334e68",
    c600="#1e3a5f",
    c700="#162d4a",
    c800="#102238",
    c900="#0b1829",
    c950="#07101c",
    name="ray_lacivert",
)

TEMA = gr.themes.Soft(
    primary_hue=RAY_LACIVERT,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    text_size=gr.themes.sizes.text_lg,
    spacing_size=gr.themes.sizes.spacing_md,
    radius_size=gr.themes.sizes.radius_md,
    font=("Helvetica Neue", "Inter", "Segoe UI", "ui-sans-serif", "system-ui", "sans-serif"),
    font_mono=("SF Mono", "DejaVu Sans Mono", "ui-monospace", "monospace"),
).set(
    body_background_fill="#f4f6f9",
    body_text_color="#0f172a",
    body_text_color_subdued="#334155",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f8fafc",
    block_background_fill="#ffffff",
    block_border_color="#cbd5e1",
    block_border_width="1px",
    block_info_text_color="#475569",
    block_label_background_fill="#f8fafc",
    block_label_text_color="#0f172a",
    block_label_text_weight="700",
    block_title_text_color="#0f172a",
    panel_background_fill="#ffffff",
    input_background_fill="#ffffff",
    input_background_fill_focus="#ffffff",
    input_border_color="#cbd5e1",
    input_border_color_focus="#1e3a5f",
    checkbox_background_color="#ffffff",
    checkbox_background_color_hover="#f1f5f9",
    checkbox_background_color_selected="#1e3a5f",
    checkbox_border_color="#64748b",
    checkbox_border_color_hover="#1e3a5f",
    checkbox_border_color_selected="#1e3a5f",
    checkbox_border_width="2px",
    checkbox_label_background_fill="#f8fafc",
    checkbox_label_background_fill_hover="#eef4fa",
    checkbox_label_background_fill_selected="#e0edf7",
    checkbox_label_text_color="#0f172a",
    checkbox_label_text_color_selected="#0f172a",
    table_even_background_fill="#ffffff",
    table_odd_background_fill="#f4f7fb",
    table_border_color="#cbd5e1",
    table_row_focus="#e8f1fa",
    table_text_color="#0f172a",
    button_primary_background_fill="#1e3a5f",
    button_primary_background_fill_hover="#162d4a",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#eef4fa",
    button_secondary_background_fill_hover="#dbe7f3",
    button_secondary_text_color="#0f172a",
)

# Tüm 104 *_dark tema değişkenini açık karşılığına eşitle (dark modda bile %100 açık tema)
for _attr in [a for a in dir(TEMA) if a.endswith("_dark") and not a.startswith("_")]:
    _acik_attr = _attr[:-5]
    if hasattr(TEMA, _acik_attr):
        setattr(TEMA, _attr, getattr(TEMA, _acik_attr))

HEAD = """
<meta name="color-scheme" content="light only">
<script>
(function() {
  try {
    var url = new URL(window.location.href);
    if (url.searchParams.get("__theme") !== "light") {
      url.searchParams.set("__theme", "light");
      window.location.replace(url.toString());
      return;
    }
  } catch (e) {}

  function kilitleAcikTema() {
    var kok = document.documentElement;
    if (kok) {
      kok.classList.remove("dark");
      kok.style.colorScheme = "light";
      kok.style.backgroundColor = "#f4f6f9";
      kok.setAttribute("data-theme", "light");
    }
    if (document.body) {
      document.body.classList.remove("dark");
      document.body.style.colorScheme = "light";
      document.body.style.backgroundColor = "#f4f6f9";
    }
    var app = document.querySelector("gradio-app");
    if (app) {
      app.classList.remove("dark");
      app.style.colorScheme = "light";
      app.style.backgroundColor = "#f4f6f9";
    }
  }

  kilitleAcikTema();
  var gozlemci = new MutationObserver(function() {
    kilitleAcikTema();
  });
  if (document.documentElement) {
    gozlemci.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
      subtree: true
    });
  }
  document.addEventListener("DOMContentLoaded", kilitleAcikTema);
  window.addEventListener("load", kilitleAcikTema);
})();
</script>
"""

JS = """
() => {
  const kilitleAcikTema = () => {
    document.documentElement.classList.remove("dark");
    document.documentElement.style.colorScheme = "light";
    if (document.body) {
      document.body.classList.remove("dark");
      document.body.style.colorScheme = "light";
    }
    document.querySelectorAll(".dark").forEach((el) => el.classList.remove("dark"));
  };
  kilitleAcikTema();
  try {
    const url = new URL(window.location.href);
    if (url.searchParams.get("__theme") !== "light") {
      url.searchParams.set("__theme", "light");
      window.history.replaceState(null, "", url.toString());
    }
  } catch (e) {}
}
"""

CSS = """
:root,
:root.dark,
.dark,
html,
html.dark,
body,
body.dark,
gradio-app,
gradio-app.dark {
  color-scheme: light !important;
  background-color: #f4f6f9 !important;
  background: #f4f6f9 !important;
  color: #0f172a !important;
  --body-background-fill: #f4f6f9 !important;
  --body-text-color: #0f172a !important;
  --body-text-color-subdued: #334155 !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f8fafc !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #cbd5e1 !important;
  --block-label-background-fill: #f8fafc !important;
  --block-label-text-color: #0f172a !important;
  --block-title-text-color: #0f172a !important;
  --block-info-text-color: #475569 !important;
  --panel-background-fill: #ffffff !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #cbd5e1 !important;
  --checkbox-background-color: #ffffff !important;
  --checkbox-label-background-fill: #f8fafc !important;
  --checkbox-label-text-color: #0f172a !important;
  --table-even-background-fill: #ffffff !important;
  --table-odd-background-fill: #f4f7fb !important;
  --table-border-color: #cbd5e1 !important;
  --table-row-focus: #e8f1fa !important;
  --table-text-color: #0f172a !important;
  --border-color-primary: #cbd5e1 !important;
  --layout-gap: 8px !important;
}

/* Simetrik, ortalanmış 1320px projeksiyon düzeni (1440x900 optimize) */
html, body {
  margin: 0 !important;
  padding: 0 !important;
  width: 100% !important;
  min-height: 100vh !important;
  font-size: 16px !important;
  line-height: 1.4 !important;
}

gradio-app {
  display: block !important;
  width: 100% !important;
  background: #f4f6f9 !important;
}

.gradio-container,
.gradio-container.gradio-container-6-33-0 {
  max-width: 1320px !important;
  width: 100% !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding: 6px 20px 24px !important;
  background: #f4f6f9 !important;
  color: #0f172a !important;
  font-size: 16px !important;
  box-sizing: border-box !important;
}

.gradio-container .main,
.gradio-container .wrap,
.gradio-container .app {
  max-width: 100% !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding-top: 2px !important;
}

.gradio-container .html-container {
  padding: 0 !important;
}

.gradio-container .gap {
  gap: 7px !important;
}

/* Footer tamamen gizli */
footer,
.footer,
footer[class*="svelte-"],
.built-with {
  display: none !important;
  visibility: hidden !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}

/* Genel yazı boyutu ve kontrast */
.gradio-container label,
.gradio-container span,
.gradio-container p,
.gradio-container input,
.gradio-container select,
.gradio-container textarea {
  color: #0f172a;
}

.gradio-container .block-info,
.gradio-container span[data-testid="block-info"],
.gradio-container .info {
  font-size: 13.5px !important;
  color: #334155 !important;
}

.gradio-container label > span,
.gradio-container fieldset > legend,
.gradio-container .label-wrap {
  font-size: 15px !important;
  font-weight: 700 !important;
  color: #0f172a !important;
  margin-bottom: 3px !important;
}

.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap {
  font-size: 15.5px !important;
  color: #0f172a !important;
  background-color: #ffffff !important;
}

/* İnce üst başlık şeridi (~80px) */
.proje-baslik {
  background: linear-gradient(135deg, #0f2942 0%, #1e3a5f 100%);
  color: #ffffff !important;
  border-radius: 12px;
  padding: 11px 18px;
  margin: 0 !important;
  box-shadow: 0 4px 14px rgba(15, 41, 66, 0.13);
}
.baslik-ust {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 14px;
}
.proje-baslik h1 {
  margin: 0 !important;
  font-size: 23px !important;
  line-height: 1.2 !important;
  font-weight: 800 !important;
  letter-spacing: -0.02em;
  color: #ffffff !important;
}
.proje-baslik p {
  margin: 4px 0 0 0 !important;
  font-size: 14px !important;
  line-height: 1.35 !important;
  color: #dbeafe !important;
}
.proje-etiketler {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.proje-etiket {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12.5px !important;
  font-weight: 600;
  background: rgba(255, 255, 255, 0.16);
  color: #ffffff !important;
  border: 1px solid rgba(255, 255, 255, 0.28);
  white-space: nowrap;
}

/* Katlanabilir "Nasıl kullanılır? (30 sn)" akordeonu (kapalı ~42px) */
.nasil-akordeon {
  background: #ffffff !important;
  border: 1px solid #bfdbfe !important;
  border-left: 5px solid #1e3a5f !important;
  border-radius: 10px !important;
  padding: 0 !important;
  margin: 0 !important;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.nasil-akordeon > button.label-wrap,
.nasil-akordeon .label-wrap {
  padding: 7px 14px !important;
  margin: 0 !important;
  min-height: 36px !important;
  background: #ffffff !important;
  color: #0f2942 !important;
  font-size: 15px !important;
  font-weight: 800 !important;
}
.nasil-akordeon .label-wrap span {
  color: #0f2942 !important;
  font-size: 15px !important;
  font-weight: 800 !important;
}
.nasil-adimlar {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  padding: 8px 14px 12px 14px;
}
@media (max-width: 900px) {
  .nasil-adimlar {
    grid-template-columns: 1fr;
  }
}
.nasil-adim {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 8px 11px;
}
.adim-no {
  flex: 0 0 26px;
  width: 26px;
  height: 26px;
  border-radius: 999px;
  background: #1e3a5f;
  color: #ffffff !important;
  font-size: 14px !important;
  font-weight: 800;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-top: 1px;
}
.adim-metin {
  font-size: 14.5px !important;
  line-height: 1.35 !important;
  color: #0f172a !important;
}
.adim-metin strong {
  color: #0f2942 !important;
}

/* Kompakt üst hat/gün seçici barı */
.kontrol-cubugu {
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 10px !important;
  padding: 5px 12px !important;
  margin: 0 !important;
  box-shadow: 0 1px 6px rgba(15, 23, 42, 0.04);
  gap: 12px !important;
}
.kontrol-cubugu .form,
.tahmin-kontrol-satir .form,
.senaryo-kontroller .form {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
.kontrol-cubugu .block {
  border: none !important;
  box-shadow: none !important;
  padding: 2px 0 !important;
  background: transparent !important;
}
.kontrol-cubugu .wrap-inner {
  min-height: 34px !important;
  padding-top: 2px !important;
  padding-bottom: 2px !important;
}

/* Checkbox ve radio kenarlıkları yüksek kontrast */
.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
  border: 2px solid #475569 !important;
  background-color: #ffffff !important;
  width: 18px !important;
  height: 18px !important;
}
.gradio-container input[type="checkbox"]:checked,
.gradio-container input[type="radio"]:checked {
  border-color: #1e3a5f !important;
  background-color: #1e3a5f !important;
}

/* Sekme başlıkları */
.tab-nav,
[role="tablist"] {
  border-bottom: 2px solid #cbd5e1 !important;
  gap: 6px !important;
  padding-bottom: 0 !important;
  margin-bottom: 4px !important;
  background: transparent !important;
}
.tab-nav button,
[role="tab"] {
  font-size: 16px !important;
  font-weight: 700 !important;
  padding: 7px 18px !important;
  color: #334155 !important;
  background: #e9eff6 !important;
  border: 1.5px solid #cbd5e1 !important;
  border-bottom: none !important;
  border-radius: 9px 9px 0 0 !important;
  margin-bottom: -2px !important;
}
.tab-nav button.selected,
[role="tab"][aria-selected="true"] {
  color: #0f2942 !important;
  background: #ffffff !important;
  border-color: #1e3a5f !important;
  border-bottom: 3px solid #ffffff !important;
}

/* Sekme açıklama kutusu (1-2 satır kompakt) */
.sekme-aciklama {
  background: #eef4fa;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #1e3a5f;
  border-radius: 8px;
  padding: 6px 12px;
  margin: 2px 0 4px 0;
  font-size: 14.5px !important;
  line-height: 1.38 !important;
  color: #0f172a !important;
}
.sekme-aciklama strong {
  color: #0f2942 !important;
}

/* Kompakt kontrol ve hazır örnek satırları */
.tahmin-kontrol-satir,
.dikkat-kontrol-satir {
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 10px !important;
  padding: 6px 10px !important;
  margin: 0 !important;
  align-items: center !important;
  gap: 8px !important;
}
.tahmin-kontrol-satir .block {
  border: none !important;
  box-shadow: none !important;
  padding: 0 4px !important;
  background: transparent !important;
}
.senaryo-ornek-satir {
  gap: 8px !important;
  margin: 0 !important;
}

button.primary,
.gradio-container button.lg.primary {
  min-height: 42px !important;
  padding: 6px 14px !important;
  font-size: 15.5px !important;
  font-weight: 700 !important;
  border-radius: 9px !important;
  background: #1e3a5f !important;
  color: #ffffff !important;
  border: none !important;
}
button.primary:hover {
  background: #152b47 !important;
}

.ornek-btn-bayram button,
button.ornek-btn-bayram {
  min-height: 42px !important;
  padding: 6px 14px !important;
  font-size: 15px !important;
  font-weight: 800 !important;
  border-radius: 9px !important;
  background: linear-gradient(135deg, #0f766e 0%, #2a9d8f 100%) !important;
  color: #ffffff !important;
  border: none !important;
  box-shadow: 0 2px 8px rgba(42, 157, 143, 0.26) !important;
}
.ornek-btn-bayram button:hover,
button.ornek-btn-bayram:hover {
  filter: brightness(0.94);
}

.ornek-btn-tatil button,
button.ornek-btn-tatil {
  min-height: 40px !important;
  padding: 6px 12px !important;
  font-size: 14.5px !important;
  font-weight: 800 !important;
  border-radius: 9px !important;
  background: linear-gradient(135deg, #c2410c 0%, #e76f51 100%) !important;
  color: #ffffff !important;
  border: none !important;
  box-shadow: 0 2px 8px rgba(231, 111, 81, 0.26) !important;
}
.ornek-btn-tatil button:hover,
button.ornek-btn-tatil:hover {
  filter: brightness(0.94);
}

.ornek-btn-yagmur button,
button.ornek-btn-yagmur {
  min-height: 40px !important;
  padding: 6px 12px !important;
  font-size: 14.5px !important;
  font-weight: 800 !important;
  border-radius: 9px !important;
  background: linear-gradient(135deg, #1d4ed8 0%, #3b82f6 100%) !important;
  color: #ffffff !important;
  border: none !important;
  box-shadow: 0 2px 8px rgba(59, 130, 246, 0.26) !important;
}
.ornek-btn-yagmur button:hover,
button.ornek-btn-yagmur:hover {
  filter: brightness(0.94);
}

.ornek-btn-soguk button,
button.ornek-btn-soguk {
  min-height: 40px !important;
  padding: 6px 12px !important;
  font-size: 14.5px !important;
  font-weight: 800 !important;
  border-radius: 9px !important;
  background: linear-gradient(135deg, #4338ca 0%, #6366f1 100%) !important;
  color: #ffffff !important;
  border: none !important;
  box-shadow: 0 2px 8px rgba(99, 102, 241, 0.26) !important;
}
.ornek-btn-soguk button:hover,
button.ornek-btn-soguk:hover {
  filter: brightness(0.94);
}

/* Sonuç alanları ve yumuşak kaydırma payı */
#tahmin-sonuc,
#senaryo-sonuc,
#dikkat-sonuc {
  scroll-margin-top: 10px;
}
.sonuc-alani {
  gap: 8px !important;
}

/* Hesaplanıyor... durum göstergesi */
@keyframes nabiz {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.8); }
}
.hesaplaniyor-durum {
  display: flex;
  align-items: center;
  gap: 10px;
  background: #eff6ff;
  border: 1.5px solid #93c5fd;
  border-left: 5px solid #1e3a5f;
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 16px !important;
  font-weight: 700;
  color: #0f2942 !important;
}
.hesaplaniyor-nokta {
  width: 11px;
  height: 11px;
  border-radius: 999px;
  background: #2a9d8f;
  display: inline-block;
  animation: nabiz 0.9s ease-in-out infinite;
}

/* KPI özet kartları (kompakt) */
.kpi-izgara {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 2px 0 4px 0;
}
@media (max-width: 900px) {
  .kpi-izgara {
    grid-template-columns: 1fr;
  }
}
.kpi-kart {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-top: 4px solid var(--vurgu, #1e3a5f);
  border-radius: 10px;
  padding: 10px 14px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.kpi-etiket {
  font-size: 12.5px !important;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #334155 !important;
  margin-bottom: 3px;
}
.kpi-deger {
  font-size: 30px !important;
  line-height: 1.08;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  color: #0f172a;
  margin-bottom: 4px;
}
.kpi-birim {
  font-size: 15px !important;
  font-weight: 600;
  color: #475569 !important;
}
.kpi-alt {
  font-size: 13.5px !important;
  line-height: 1.3;
  color: #1e293b !important;
}
.mini-rozet {
  display: inline-block;
  margin-left: 4px;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 11.5px !important;
  font-weight: 700;
  background: #fef3c7;
  color: #92400e !important;
  border: 1px solid #f59e0b;
}

/* Senaryo 3 mini-metrik sonuç kartı + dinamik yorum */
.senaryo-sonuc-kapsayici {
  margin: 2px 0 4px 0;
}
.senaryo-kart {
  background: #ffffff;
  border: 1.5px solid #cbd5e1;
  border-radius: 12px;
  padding: 8px 13px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
}
.senaryo-ust {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  margin-bottom: 6px;
}
.model-hap {
  display: inline-block;
  padding: 3px 11px;
  border-radius: 999px;
  color: #ffffff !important;
  font-size: 13px !important;
  font-weight: 700;
}
.senaryo-tarih {
  font-size: 14.5px !important;
  font-weight: 700;
  color: #1e293b !important;
}
.senaryo-kosullar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-left: auto;
}
.senaryo-etiket {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 6px;
  background: #f1f5f9;
  border: 1px solid #cbd5e1;
  font-size: 13px !important;
  font-weight: 600;
  color: #0f172a !important;
}
.senaryo-metrik-izgara {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  align-items: stretch;
}
@media (max-width: 900px) {
  .senaryo-metrik-izgara {
    grid-template-columns: 1fr !important;
  }
}
.senaryo-metrik {
  border-radius: 10px;
  padding: 6px 11px;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.senaryo-metrik.kucuk {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  color: #0f172a !important;
}
.senaryo-metrik.vurgulu {
  padding: 7px 13px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
}
.vurgulu-artis {
  background: #e6f6f3;
  border: 2px solid #2a9d8f;
  color: #115e59 !important;
}
.vurgulu-azalis {
  background: #fdf0ec;
  border: 2px solid #e76f51;
  color: #9a3412 !important;
}
.vurgulu-notr {
  background: #f1f5f9;
  border: 2px solid #64748b;
  color: #1e293b !important;
}
.metrik-baslik {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 12.5px !important;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: #334155 !important;
}
.vurgulu .metrik-baslik {
  color: inherit !important;
}
.etki-etiket {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 11px !important;
  font-weight: 800;
  text-transform: none;
  letter-spacing: 0;
  background: rgba(255, 255, 255, 0.8);
  border: 1px solid currentColor;
  color: inherit !important;
  white-space: nowrap;
}
.metrik-yuzde {
  font-variant-numeric: tabular-nums;
  line-height: 1.1;
  margin: 3px 0 2px 0;
}
.vurgulu .metrik-yuzde {
  font-size: 31px !important;
  font-weight: 900;
  color: inherit !important;
}
.kucuk .metrik-yuzde {
  font-size: 20px !important;
  font-weight: 800;
}
.yuzde-artis {
  color: #0f766e !important;
}
.yuzde-azalis {
  color: #c2410c !important;
}
.yuzde-notr {
  color: #475569 !important;
}
.metrik-aralik {
  font-size: 13.5px !important;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: #334155 !important;
}
.vurgulu .metrik-aralik {
  color: inherit !important;
  font-weight: 700;
}
.metrik-fark {
  opacity: 0.88;
}
.senaryo-yorum {
  margin-top: 6px;
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 5px solid #2a9d8f;
  border-radius: 8px;
  padding: 6px 11px;
  font-size: 14.5px !important;
  line-height: 1.35 !important;
  color: #0f172a !important;
}
.senaryo-yorum strong {
  color: #0f2942 !important;
}

/* Dikkat haritası sabit yorum notu */
.dikkat-notu {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 5px solid #2a9d8f;
  border-radius: 8px;
  padding: 9px 14px;
  margin-top: 4px;
  font-size: 15px !important;
  line-height: 1.4 !important;
  color: #0f172a !important;
}
.dikkat-notu strong {
  color: #0f766e !important;
}

/* Hata kutusu */
.hata-kutu {
  background: #fef2f2;
  border: 1px solid #fca5a5;
  border-left: 5px solid #dc2626;
  border-radius: 10px;
  padding: 10px 14px;
  margin: 4px 0;
  color: #7f1d1d !important;
}
.hata-baslik {
  font-size: 16px !important;
  font-weight: 800;
  margin-bottom: 2px;
  color: #7f1d1d !important;
}
.hata-metin {
  font-size: 15px !important;
  color: #7f1d1d !important;
}

/* Tablo: açık zemin, zebra satırlar, yüksek kontrast */
.tablo-kutu,
.tablo-kutu .table-wrap,
.tablo-kutu table {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #cbd5e1 !important;
}
.tablo-kutu table {
  font-family: "Helvetica Neue", Inter, "Segoe UI", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 15.5px !important;
  font-variant-numeric: tabular-nums !important;
  width: 100% !important;
  border-collapse: collapse !important;
}
.tablo-kutu thead,
.tablo-kutu thead tr,
.tablo-kutu th {
  background: #e2eaf4 !important;
  color: #0f172a !important;
  font-family: "Helvetica Neue", Inter, "Segoe UI", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 15.5px !important;
  font-weight: 800 !important;
  border-color: #cbd5e1 !important;
  padding: 9px 12px !important;
}
.tablo-kutu tbody tr:nth-child(odd),
.tablo-kutu tbody tr:nth-child(odd) td,
.tablo-kutu tbody tr:nth-child(odd) .cell-wrap {
  background: #ffffff !important;
  background-color: #ffffff !important;
  color: #0f172a !important;
}
.tablo-kutu tbody tr:nth-child(even),
.tablo-kutu tbody tr:nth-child(even) td,
.tablo-kutu tbody tr:nth-child(even) .cell-wrap {
  background: #eef4fa !important;
  background-color: #eef4fa !important;
  color: #0f172a !important;
}
.tablo-kutu td,
.tablo-kutu td span,
.tablo-kutu td input,
.tablo-kutu .cell-wrap {
  font-family: "Helvetica Neue", Inter, "Segoe UI", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 15.5px !important;
  font-variant-numeric: tabular-nums !important;
  font-weight: 500 !important;
  color: #0f172a !important;
  border-color: #dbe3ec !important;
}
.tablo-kutu td {
  padding: 8px 12px !important;
}

/* Senaryo kontrol paneli (kompakt) */
.senaryo-kontroller {
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 10px !important;
  padding: 5px 10px !important;
  margin: 0 !important;
  gap: 4px !important;
}
.senaryo-kontroller .block {
  border: none !important;
  box-shadow: none !important;
  padding: 1px 4px !important;
  background: transparent !important;
}
.senaryo-satir-a {
  align-items: center !important;
}

/* Model karnesi: 3 kompakt kart (seçili model vurgulu) */
.karne-kapsayici {
  margin: 2px 0 2px 0;
}
.karne-izgara {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  align-items: stretch;
}
@media (max-width: 960px) {
  .karne-izgara {
    grid-template-columns: 1fr;
  }
}
.karne-kart {
  background: #f8fafc;
  border: 1.5px solid #cbd5e1;
  border-top: 3.5px solid var(--model-renk, #1e3a5f);
  border-radius: 9px;
  padding: 5px 10px 6px 10px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease;
}
.karne-kart.secili {
  background: var(--model-acik, #eef8f6);
  border: 2px solid var(--model-renk, #2a9d8f);
  border-top: 4px solid var(--model-renk, #2a9d8f);
  box-shadow: 0 3px 10px rgba(15, 23, 42, 0.09);
}
.karne-ust {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.karne-ad {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 14.5px !important;
  font-weight: 800;
  color: #0f172a !important;
  line-height: 1.2;
}
.karne-nokta {
  width: 9px;
  height: 9px;
  border-radius: 999px;
  background: var(--model-renk, #1e3a5f);
  flex: 0 0 9px;
}
.karne-rozetler {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
}
.karne-secili-rozet {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  background: var(--model-renk, #2a9d8f);
  color: #ffffff !important;
  font-size: 11.5px !important;
  font-weight: 800;
  line-height: 1.35;
}
.karne-sira {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  background: #e2e8f0;
  color: #0f2942 !important;
  font-size: 12px !important;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  line-height: 1.35;
}
.karne-kart.secili .karne-sira {
  background: #ffffff;
  border: 1px solid var(--model-renk, #2a9d8f);
}
.karne-metrikler {
  display: grid;
  grid-template-columns: 1.05fr 0.92fr 1.13fr;
  gap: 5px;
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid #dbe3ec;
  border-radius: 7px;
  padding: 4px 7px;
  align-items: stretch;
}
.karne-metrik {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 2px;
}
.karne-m-etiket {
  font-size: 11px !important;
  font-weight: 700;
  color: #475569 !important;
  line-height: 1.15;
  white-space: nowrap;
}
.karne-m-deger {
  margin-top: auto;
  font-size: 15px !important;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  color: #0f172a !important;
  line-height: 1.15;
}
.karne-m-deger.ana {
  font-size: 16.5px !important;
  color: var(--model-renk, #0f2942) !important;
}
.karne-neden {
  font-size: 13px !important;
  line-height: 1.3 !important;
  color: #1e293b !important;
}
.karne-not {
  margin-top: 3px;
  font-size: 12.5px !important;
  font-weight: 600;
  color: #475569 !important;
  line-height: 1.25;
}

/* Üç model aynı senaryoda karşılaştırma tablosu */
.uc-model-kart {
  margin-top: 7px;
  background: #ffffff;
  border: 1.5px solid #cbd5e1;
  border-radius: 11px;
  padding: 8px 14px 10px 14px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.uc-model-ust {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 6px;
}
.uc-model-baslik {
  font-size: 15px !important;
  font-weight: 800;
  color: #0f2942 !important;
}
.uc-model-alt {
  font-size: 13px !important;
  font-weight: 600;
  color: #475569 !important;
}
.uc-model-tablo {
  width: 100%;
  border-collapse: collapse;
  font-size: 15px !important;
  font-variant-numeric: tabular-nums;
  background: #ffffff !important;
}
.uc-model-tablo thead th {
  background: #e2eaf4 !important;
  color: #0f172a !important;
  font-size: 14px !important;
  font-weight: 800;
  text-align: left;
  padding: 6px 11px;
  border: 1px solid #cbd5e1;
}
.uc-model-tablo thead th.sayi-sutun {
  text-align: right;
}
.uc-model-tablo tbody td {
  padding: 7px 12px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #0f172a !important;
  vertical-align: middle;
}
.uc-model-tablo tbody tr:nth-child(even) td {
  background: #f8fafc;
}
.uc-model-tablo tbody tr.secili-satir td {
  background: var(--model-acik, #eef8f6) !important;
  font-weight: 800;
}
.uc-model-tablo tbody tr.secili-satir td:first-child {
  box-shadow: inset 4px 0 0 var(--model-renk, #2a9d8f);
}
.uc-model-ad {
  font-weight: 700;
}
.uc-model-ad-ic {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.uc-nokta {
  width: 10px;
  height: 10px;
  border-radius: 999px;
  display: inline-block;
  flex: 0 0 10px;
}
.uc-secili-rozet {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  background: var(--model-renk, #2a9d8f);
  color: #ffffff !important;
  font-size: 11.5px !important;
  font-weight: 800;
  line-height: 1.3;
}
.uc-deger {
  text-align: right;
  font-size: 15.5px !important;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.uc-model-tablo tbody td.yuzde-azalis {
  color: #c2410c !important;
}
.uc-model-tablo tbody td.yuzde-artis {
  color: #0f766e !important;
}
.uc-model-tablo tbody td.yuzde-notr {
  color: #475569 !important;
}
.uc-model-yorum {
  margin-top: 7px;
  border-radius: 8px;
  padding: 7px 12px;
  font-size: 14.5px !important;
  font-weight: 600;
  line-height: 1.38 !important;
  color: #0f172a !important;
}
.uc-model-yorum.uyari {
  background: #fffbeb;
  border: 1px solid #fcd34d;
  border-left: 5px solid #d97706;
}
.uc-model-yorum.uyum {
  background: #f0fdfa;
  border: 1px solid #99f6e4;
  border-left: 5px solid #2a9d8f;
}

/* Grafik kapsayıcıları açık zemin */
.gradio-container .plot-container,
.gradio-container .image-container,
.gradio-container .svelte-1ipelgc {
  background: #ffffff !important;
}
"""


# ---------------------------------------------------------------------------
# Gradio Arayüzü
# ---------------------------------------------------------------------------

MODEL_SECENEKLERI = [(AD[k], k) for k in MODEL_SIRASI]

with gr.Blocks(title="İstanbul Raylı Sistem Saatlik Yolcu Tahmini") as demo:
    gr.HTML(
        """
        <div class="proje-baslik">
          <div class="baslik-ust">
            <h1>İstanbul Raylı Sistem Saatlik Yolcu Tahmini</h1>
            <div class="proje-etiketler">
              <span class="proje-etiket">Görülmemiş test dönemi</span>
              <span class="proje-etiket">168 sa (7 gün) → 24 sa</span>
              <span class="proje-etiket">Ölçüt: WAPE (%)</span>
            </div>
          </div>
          <p>İBB Açık Veri (2022–2024) · Son 7 günlük yolcu verisinden sonraki 24 saati tahmin eden derin öğrenme modellerinin canlı demosu</p>
        </div>
        """
    )

    with gr.Accordion("Nasıl kullanılır? (30 sn) ▸", open=False, elem_classes=["nasil-akordeon"]):
        gr.HTML(
            """
            <div class="nasil-adimlar">
              <div class="nasil-adim">
                <span class="adim-no">1</span>
                <div class="adim-metin"><strong>Hat ve günü seç:</strong> Aşağıdan raylı sistem hattını ve test gününü belirleyin.</div>
              </div>
              <div class="nasil-adim">
                <span class="adim-no">2</span>
                <div class="adim-metin"><strong>Hazır örnek veya buton:</strong> Tek tıkla hazır örneği çalıştırın ya da parametreleri seçip butona basın.</div>
              </div>
              <div class="nasil-adim">
                <span class="adim-no">3</span>
                <div class="adim-metin"><strong>Grafiği oku:</strong> Siyah = gerçek, kesikli gri = geçen hafta tabanı, renkli çizgiler = modellerimiz.</div>
              </div>
            </div>
            """
        )

    with gr.Row(elem_classes=["kontrol-cubugu"]):
        hat = gr.Dropdown(
            choices=V.hatlar,
            value=VARSAYILAN_HAT,
            label="Raylı sistem hattı (tüm sekmelerde ortak)",
            scale=1,
        )
        gun = gr.Dropdown(
            choices=GUNLER,
            value=VARSAYILAN_GUN,
            label="Tahmin günü (00:00'dan itibaren 24 sa · varsayılan: 10 Nis Ramazan Bayramı)",
            scale=1,
        )

    with gr.Tabs():
        with gr.Tab("Tahmin"):
            gr.HTML(
                '<div class="sekme-aciklama">'
                "<strong>Tahmin:</strong> Seçili hat ve günde modellerin 24 saatlik tahminini gerçek veri (siyah) "
                "ve geçen hafta tabanıyla (kesikli gri) karşılaştırır."
                "</div>"
            )
            with gr.Row(equal_height=True, elem_classes=["tahmin-kontrol-satir"]):
                sec = gr.CheckboxGroup(
                    choices=MODEL_SECENEKLERI,
                    value=MODEL_SIRASI,
                    label="Karşılaştırılacak modeller",
                    scale=4,
                )
                b1 = gr.Button("Tahmin et", variant="primary", scale=1)
                ornek_bayram_btn = gr.Button(
                    "Örnek: Ramazan Bayramı (Marmaray, 10 Nis)",
                    elem_classes=["ornek-btn-bayram"],
                    scale=3,
                )

            with gr.Column(elem_id="tahmin-sonuc", elem_classes=["sonuc-alani"]):
                tahmin_ozet = gr.HTML()
                g1 = gr.Plot(format="png", show_label=False)
                t1 = gr.Dataframe(
                    headers=TAHMIN_SUTUNLARI,
                    interactive=False,
                    label="Günlük toplam ve hata (WAPE) karşılaştırma tablosu",
                    elem_classes=["tablo-kutu"],
                )

            b1.click(
                _hesaplaniyor_html, None, [tahmin_ozet], queue=False, show_progress="hidden"
            ).then(
                sekil_tahmin, [hat, gun, sec], [tahmin_ozet, g1, t1], show_progress="minimal"
            ).then(
                None, None, None, js=_kaydir_js("tahmin-sonuc")
            )
            ornek_bayram_btn.click(
                _hesaplaniyor_html, None, [tahmin_ozet], queue=False, show_progress="hidden"
            ).then(
                ornek_tahmin_bayram,
                inputs=[],
                outputs=[hat, gun, sec, tahmin_ozet, g1, t1],
                show_progress="minimal",
            ).then(
                None, None, None, js=_kaydir_js("tahmin-sonuc")
            )

        with gr.Tab("Senaryo: ya ... olsaydı?"):
            gr.HTML(
                '<div class="sekme-aciklama">'
                "<strong>Senaryo:</strong> Seçili günde resmi tatil, yağış veya sıcaklık değişseydi yolcu sayısının "
                "saatlere göre nasıl etkileneceğini gösterir (hazır örnekler M2 · 5 Mart 2024 · LSTM)."
                "</div>"
            )
            with gr.Row(equal_height=True, elem_classes=["senaryo-ornek-satir"]):
                ornek_s1_btn = gr.Button(
                    "Örnek 1: Normal iş günü tatil olsaydı",
                    elem_classes=["ornek-btn-tatil"],
                )
                ornek_s2_btn = gr.Button(
                    "Örnek 2: Yağmurlu gün (10 mm/sa)",
                    elem_classes=["ornek-btn-yagmur"],
                )
                ornek_s3_btn = gr.Button(
                    "Örnek 3: Tatil + yağmur birlikte",
                    elem_classes=["ornek-btn-soguk"],
                )

            with gr.Column(elem_classes=["senaryo-kontroller"]):
                with gr.Row(elem_classes=["senaryo-satir-a"]):
                    mdl = gr.Radio(
                        choices=MODEL_SECENEKLERI,
                        value=VARSAYILAN_SENARYO_MODEL,
                        label="Senaryo modeli (varsayılan: LSTM)",
                        scale=4,
                    )
                    tat = gr.Checkbox(
                        value=True,
                        label="Bu gün resmi tatil olsun",
                        scale=2,
                    )
                    b2 = gr.Button("Senaryoyu çalıştır", variant="primary", scale=2)
                model_karne = gr.HTML(value=_model_karnesi_html(VARSAYILAN_SENARYO_MODEL))
                with gr.Row(equal_height=True):
                    yag = gr.Slider(
                        minimum=0,
                        maximum=15,
                        value=0,
                        step=0.5,
                        label="Saatlik yağış (mm/sa · 0 = gerçek)",
                        scale=1,
                    )
                    sic = gr.Slider(
                        minimum=-15,
                        maximum=15,
                        value=0,
                        step=1,
                        label="Sıcaklık farkı (°C · 0 = gerçek)",
                        scale=1,
                    )

            with gr.Column(elem_id="senaryo-sonuc", elem_classes=["sonuc-alani"]):
                senaryo_ozet = gr.HTML()
                g2 = gr.Plot(format="png", show_label=False)

            mdl.change(
                _model_karnesi_html,
                inputs=[mdl],
                outputs=[model_karne],
                queue=False,
                show_progress="hidden",
            )
            b2.click(
                _hesaplaniyor_html, None, [senaryo_ozet], queue=False, show_progress="hidden"
            ).then(
                sekil_senaryo, [hat, gun, mdl, tat, yag, sic], [senaryo_ozet, g2], show_progress="minimal"
            ).then(
                None, None, None, js=_kaydir_js("senaryo-sonuc")
            )
            ornek_s1_btn.click(
                _hesaplaniyor_html, None, [senaryo_ozet], queue=False, show_progress="hidden"
            ).then(
                ornek_senaryo_tatil,
                inputs=[],
                outputs=[hat, gun, mdl, tat, yag, sic, model_karne, senaryo_ozet, g2],
                show_progress="minimal",
            ).then(
                None, None, None, js=_kaydir_js("senaryo-sonuc")
            )
            ornek_s2_btn.click(
                _hesaplaniyor_html, None, [senaryo_ozet], queue=False, show_progress="hidden"
            ).then(
                ornek_senaryo_yagmur,
                inputs=[],
                outputs=[hat, gun, mdl, tat, yag, sic, model_karne, senaryo_ozet, g2],
                show_progress="minimal",
            ).then(
                None, None, None, js=_kaydir_js("senaryo-sonuc")
            )
            ornek_s3_btn.click(
                _hesaplaniyor_html, None, [senaryo_ozet], queue=False, show_progress="hidden"
            ).then(
                ornek_senaryo_tatil_yagmur,
                inputs=[],
                outputs=[hat, gun, mdl, tat, yag, sic, model_karne, senaryo_ozet, g2],
                show_progress="minimal",
            ).then(
                None, None, None, js=_kaydir_js("senaryo-sonuc")
            )

        with gr.Tab("Dikkat haritası"):
            gr.HTML(
                '<div class="sekme-aciklama">'
                "<strong>Dikkat haritası:</strong> LSTM modelinin 24 saatlik tahminde geçmiş 7 günün (168 saat) "
                "hangi saatlerine daha çok baktığını gösterir."
                "</div>"
            )
            with gr.Row(equal_height=True, elem_classes=["dikkat-kontrol-satir"]):
                ornek_dikkat_btn = gr.Button(
                    "Örnek: Bayram günü dikkat haritası (Marmaray, 10 Nisan 2024)",
                    elem_classes=["ornek-btn-bayram"],
                    scale=3,
                )
                b3 = gr.Button("Göster", variant="primary", scale=1)

            with gr.Column(elem_id="dikkat-sonuc", elem_classes=["sonuc-alani"]):
                dikkat_durum = gr.HTML()
                g3 = gr.Plot(format="png", show_label=False)
                gr.HTML(
                    f'<div class="dikkat-notu"><strong>Nasıl okunur?</strong> {escape(DIKKAT_YORUM_NOTU)}</div>'
                )

            b3.click(
                _hesaplaniyor_html, None, [dikkat_durum], queue=False, show_progress="hidden"
            ).then(
                sekil_dikkat, [hat, gun], [dikkat_durum, g3], show_progress="minimal"
            ).then(
                None, None, None, js=_kaydir_js("dikkat-sonuc")
            )
            ornek_dikkat_btn.click(
                _hesaplaniyor_html, None, [dikkat_durum], queue=False, show_progress="hidden"
            ).then(
                ornek_dikkat_bayram,
                inputs=[],
                outputs=[hat, gun, dikkat_durum, g3],
                show_progress="minimal",
            ).then(
                None, None, None, js=_kaydir_js("dikkat-sonuc")
            )

    ortak_girdiler = [hat, gun, sec, mdl, tat, yag, sic]
    ortak_ciktilar = [tahmin_ozet, g1, t1, senaryo_ozet, g2, dikkat_durum, g3]
    demo.load(_ilk_yukleme, [], ortak_ciktilar)
    hat.input(_hepsini_yukle, ortak_girdiler, ortak_ciktilar)
    gun.input(_hepsini_yukle, ortak_girdiler, ortak_ciktilar)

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
