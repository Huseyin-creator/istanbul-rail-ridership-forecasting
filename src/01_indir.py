"""İBB Açık Veri 'Saatlik Toplu Ulaşım Veri Seti'ni ay ay indirir, hat-saat düzeyinde
toplar (data/interim/hourly_YYYYMM.parquet) ve ham CSV'yi siler (ayda ~1,5 GB).

Kaynak: https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set
Lisans: İBB Açık Veri Lisansı
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
HAM, ARA = KOK / "data/raw", KOK / "data/interim"
API = "https://data.ibb.gov.tr/api/3/action/package_show?id=hourly-public-transport-data-set"
ANAHTAR = ["transition_date", "transition_hour", "transport_type_id", "road_type", "line", "line_name"]


def kaynaklar(bas="202201", bit="209912"):
    d = json.load(urllib.request.urlopen(API, timeout=60))["result"]["resources"]
    out = []
    for r in d:
        ay = r["url"].rsplit("_", 1)[-1][:6]
        if bas <= ay <= bit and (r.get("size") or 0) > 10_000:
            out.append((ay, r["url"], int(r["size"])))
    return sorted(out)


def indir(url, hedef, boyut, deneme=4):
    """Sunucu byte-range desteklemiyor ve uzun indirmeleri rastgele kesiyor. Dosya en fazla
    `deneme` kez baştan indirilir, en uzun kopya tutulur. CSV tarih sırasında olduğundan kesik
    bir kopya ayın ilk günlerini eksiksiz içerir; yarım kalan son gün `topla` içinde atılır
    ve eksik günler sonraki adımda veri boşluğu (NaN) olarak işaretlenir.
    Dönen değer: dosya tam mı."""
    en_iyi = 0
    gecici = hedef.with_suffix(".part")
    for _ in range(deneme):
        subprocess.run(["curl", "-sS", "--speed-limit", "200000", "--speed-time", "30", "-o", str(gecici), url], stderr=subprocess.DEVNULL)
        n = gecici.stat().st_size if gecici.exists() else 0
        if n > en_iyi:
            gecici.replace(hedef); en_iyi = n
        if en_iyi >= boyut:
            return True
    return False


def topla(csv, cikti, tam=True):
    parcalar = []
    for ch in pd.read_csv(csv, chunksize=3_000_000, dtype=str, usecols=ANAHTAR + ["number_of_passage", "number_of_passenger"],
                          on_bad_lines="skip"):
        for c in ("number_of_passage", "number_of_passenger"):
            ch[c] = pd.to_numeric(ch[c], errors="coerce").fillna(0)
        parcalar.append(ch.groupby(ANAHTAR, dropna=False)[["number_of_passage", "number_of_passenger"]].sum())
    s = pd.concat(parcalar).groupby(level=list(range(len(ANAHTAR))), dropna=False).sum().reset_index()
    s = s[s.transition_date.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)]
    if not tam:  # kesik indirme: yarım kalan son günü at
        s = s[s.transition_date < s.transition_date.max()]
    s.to_parquet(cikti, index=False)
    return s


if __name__ == "__main__":
    HAM.mkdir(parents=True, exist_ok=True); ARA.mkdir(parents=True, exist_ok=True)
    for ay, url, boyut in kaynaklar(*(sys.argv[1:3] or ["202201"])):
        cikti = ARA / f"hourly_{ay}.parquet"
        if cikti.exists():
            continue
        csv = HAM / f"hourly_{ay}.csv"
        t = time.time(); tam = indir(url, csv, boyut)
        s = topla(csv, cikti, tam); csv.unlink()
        print(f"{ay}: {len(s):,} satır, {s.transition_date.nunique()} gün, {'tam' if tam else 'KESİK'}, {time.time()-t:.0f} sn", flush=True)
