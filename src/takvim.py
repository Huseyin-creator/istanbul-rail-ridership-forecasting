"""Takvim özellikleri: resmi tatiller, arife, okul tatilleri.

Resmi tatiller `holidays` paketinden (Türkiye) gelir. Okul tatilleri MEB çalışma
takviminden elle girildi (2021-22, 2022-23, 2023-24, 2024-25 eğitim yılları).
"""
import datetime as dt

import holidays
import pandas as pd

# MEB: (başlangıç, bitiş) — her iki gün dahil
OKUL_TATILLERI = [
    ("2022-01-24", "2022-02-04"),  # 2021-22 yarıyıl
    ("2022-04-18", "2022-04-22"),  # 2021-22 2. dönem ara tatil
    ("2022-06-18", "2022-09-11"),  # yaz tatili
    ("2022-11-14", "2022-11-18"),  # 2022-23 1. dönem ara tatil
    ("2023-01-21", "2023-02-19"),  # yarıyıl (6 Şubat depremi sonrası 20 Şubat'a uzatıldı)
    ("2023-04-17", "2023-04-21"),  # 2. dönem ara tatil
    ("2023-06-17", "2023-09-10"),  # yaz tatili
    ("2023-11-13", "2023-11-17"),  # 2023-24 1. dönem ara tatil
    ("2024-01-20", "2024-02-04"),  # yarıyıl
    ("2024-04-08", "2024-04-12"),  # 2. dönem ara tatil (Ramazan Bayramı ile birleşik)
    ("2024-06-15", "2024-09-08"),  # yaz tatili
    ("2024-11-11", "2024-11-15"),  # 2024-25 1. dönem ara tatil
]


def okul_tatili_gunleri():
    gunler = set()
    for a, b in OKUL_TATILLERI:
        for g in pd.date_range(a, b, freq="D"):
            gunler.add(g.date())
    return gunler


def tatil_tablosu(bas="2021-12-01", bit="2025-02-01"):
    """Günlük tablo: resmi_tatil, arife (yarım gün), okul_tatili, tatil_adi."""
    gunler = pd.date_range(bas, bit, freq="D")
    tr = holidays.Turkey(years=range(gunler[0].year, gunler[-1].year + 1))
    okul = okul_tatili_gunleri()
    satirlar = []
    for g in gunler:
        d = g.date()
        ad = tr.get(d)
        yarim = ad is not None and ("Eve" in ad or "Arife" in ad or "arife" in ad.lower())
        tam = ad is not None and not yarim
        # Bayram arifeleri `holidays` paketinde her zaman yok; bayramın 1. gününden önceki gün
        sonraki = tr.get(d + dt.timedelta(days=1))
        if not tam and ad is None and sonraki and ("Ramazan" in sonraki or "Kurban" in sonraki or "Cumhuriyet" in sonraki):
            yarim = True  # dini bayram arifesi ve 28 Ekim: resmi yarım gün
        satirlar.append({
            "tarih": g,
            "resmi_tatil": int(tam),
            "arife": int(yarim),
            "okul_tatili": int(d in okul),
            "tatil_adi": ad or "",
        })
    return pd.DataFrame(satirlar)


if __name__ == "__main__":
    t = tatil_tablosu()
    print(t[(t.resmi_tatil == 1) | (t.arife == 1)].to_string())
