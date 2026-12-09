"""Aylık hat-saat toplamlarından modelleme tablosunu kurar.

Çıktılar (data/processed/):
  yolcu.parquet      saat × hat geniş tablo (number_of_passage = turnike geçişi); eksik gün NaN
  ozellikler.parquet saat başına takvim + hava özellikleri (gelecek için bilinen değişkenler)
  hatlar.json        seçilen hatlar ve seçim gerekçesi istatistikleri
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from takvim import tatil_tablosu

KOK = Path(__file__).resolve().parents[1]
ARA, CIK = KOK / "data/interim", KOK / "data/processed"

# Dönem boyunca kesintisiz veri veren ve günlük ortalaması ≥ 20 bin geçiş olan hatlar seçilir.
MIN_GUNLUK = 20_000
MIN_KAPSAMA = 0.97


def yukle():
    parcalar = [pd.read_parquet(p) for p in sorted(ARA.glob("hourly_*.parquet"))]
    s = pd.concat(parcalar, ignore_index=True)
    s = s[s.road_type == "RAYLI"].copy()
    s["zaman"] = pd.to_datetime(s.transition_date) + pd.to_timedelta(s.transition_hour.astype(int), unit="h")
    s["hat"] = s.line_name.fillna(s.line).str.strip()
    return s.groupby(["zaman", "hat"]).number_of_passage.sum().unstack("hat")


def main():
    CIK.mkdir(parents=True, exist_ok=True)
    genis = yukle().sort_index()
    tam = pd.date_range(genis.index.min().normalize(), genis.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
    genis = genis.reindex(tam)

    # Bir günde sistemde hiç kayıt yoksa (veri boşluğu) o gün tüm hatlar NaN kalır.
    gun = genis.index.normalize()
    sistem_gunluk = genis.sum(axis=1, min_count=1).groupby(gun).sum(min_count=1)
    bos_gunler = set(sistem_gunluk[sistem_gunluk.isna() | (sistem_gunluk < 0.3 * sistem_gunluk.median())].index)

    gunluk = genis.groupby(gun).sum(min_count=1)
    istat = pd.DataFrame({
        "gunluk_ortalama": gunluk.mean(),
        "kapsama": (gunluk > 0).mean(),
        "ilk_gun": gunluk.apply(lambda c: c[c > 0].index.min()),
    })
    secilen = istat[(istat.gunluk_ortalama >= MIN_GUNLUK) & (istat.kapsama >= MIN_KAPSAMA)].sort_values("gunluk_ortalama", ascending=False)
    yolcu = genis[secilen.index].copy()
    # Hat çalışıyorken kaydı olmayan saat = 0 geçiş (gece saatleri); boş günler NaN
    yolcu = yolcu.fillna(0.0)
    yolcu.loc[yolcu.index.normalize().isin(list(bos_gunler))] = np.nan
    yolcu.index.name = "zaman"
    yolcu.to_parquet(CIK / "yolcu.parquet")

    # --- Özellikler (geleceği bilinen değişkenler) ---
    z = yolcu.index
    tt = tatil_tablosu(str(z.min().date()), str(z.max().date())).set_index("tarih")
    f = pd.DataFrame(index=z)
    saat, hg = z.hour.values, z.day_of_week.values
    f["saat_sin"], f["saat_cos"] = np.sin(2 * np.pi * saat / 24), np.cos(2 * np.pi * saat / 24)
    f["gun_sin"], f["gun_cos"] = np.sin(2 * np.pi * hg / 7), np.cos(2 * np.pi * hg / 7)
    f["cumartesi"], f["pazar"] = (hg == 5).astype(float), (hg == 6).astype(float)
    g = z.normalize()
    for c in ["resmi_tatil", "arife", "okul_tatili"]:
        f[c] = tt[c].reindex(g).fillna(0).values.astype(float)
    # Arife öğleden sonra yarım gün
    f["arife"] = f["arife"] * (saat >= 13)
    yil_gunu = z.day_of_year.values
    f["yil_sin"], f["yil_cos"] = np.sin(2 * np.pi * yil_gunu / 365.25), np.cos(2 * np.pi * yil_gunu / 365.25)

    hava = pd.read_csv(KOK / "data/external/hava_istanbul.csv", skiprows=3)
    hava.columns = ["zaman", "sicaklik", "yagis"]
    hava = hava.set_index(pd.to_datetime(hava.zaman)).drop(columns="zaman").reindex(z).interpolate(limit=6).fillna(0)
    f["sicaklik"] = (hava.sicaklik.values - 15.0) / 8.0
    f["yagis"] = np.log1p(hava.yagis.values)
    f.index.name = "zaman"
    f.to_parquet(CIK / "ozellikler.parquet")

    bilgi = {
        "donem": [str(z.min()), str(z.max())],
        "saat_sayisi": len(z),
        "bos_gun_sayisi": len(bos_gunler),
        "bos_gunler": sorted(str(d.date()) for d in bos_gunler),
        "secim_kurali": f"günlük ortalama >= {MIN_GUNLUK} geçiş ve gün kapsaması >= {MIN_KAPSAMA}",
        "hatlar": {h: {"gunluk_ortalama": round(float(r.gunluk_ortalama)), "kapsama": round(float(r.kapsama), 4)}
                   for h, r in secilen.iterrows()},
        "elenen": {h: {"gunluk_ortalama": round(float(r.gunluk_ortalama)) if pd.notna(r.gunluk_ortalama) else None,
                       "kapsama": round(float(r.kapsama), 4)}
                   for h, r in istat.drop(secilen.index).iterrows()},
        "ozellikler": list(f.columns),
    }
    (CIK / "hatlar.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2))
    print(json.dumps({k: bilgi[k] for k in ["donem", "saat_sayisi", "bos_gun_sayisi", "hatlar"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
