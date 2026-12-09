"""Keşifsel veri analizi: veri setinin özellikleri ve grafikler (outputs/eda.json, outputs/sekiller/eda_*.png)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from veri import BOLMELER, H, L, baslangiclar, yukle

KOK = Path(__file__).resolve().parents[1]
SEK = KOK / "outputs/sekiller"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def main():
    SEK.mkdir(parents=True, exist_ok=True)
    v = yukle()
    y = pd.DataFrame(v.y, index=v.zaman, columns=v.hatlar)
    f = pd.DataFrame(v.x, index=v.zaman, columns=v.ozellik_adlari)
    gunluk = y.resample("D").sum(min_count=1)
    bilgi = json.loads((KOK / "data/processed/hatlar.json").read_text())

    ornek = {b: len(baslangiclar(v, b)) for b in BOLMELER}
    eda = {
        "donem": bilgi["donem"], "saat": len(y), "hat_sayisi": len(v.hatlar), "hatlar": v.hatlar,
        "bos_gun_sayisi": bilgi["bos_gun_sayisi"], "bos_gunler": bilgi["bos_gunler"],
        "toplam_gecis": float(np.nansum(v.y)),
        "gunluk_ortalama_sistem": float(gunluk.sum(axis=1, min_count=1).mean()),
        "hat_gunluk_ortalama": {h: float(gunluk[h].mean()) for h in v.hatlar},
        "pay": {h: float(gunluk[h].sum() / gunluk.sum().sum()) for h in v.hatlar},
        "ornek_sayisi": ornek, "bolmeler": BOLMELER, "L": L, "H": H,
        "ozellikler": v.ozellik_adlari, "elenen_hatlar": bilgi["elenen"],
    }
    is_gunu = (y.index.day_of_week < 5) & (f.resmi_tatil.values == 0)
    sistem = y.sum(axis=1, min_count=1)
    prof_ig = sistem[is_gunu].groupby(sistem[is_gunu].index.hour).mean()
    prof_ct = sistem[y.index.day_of_week == 5].groupby(sistem[y.index.day_of_week == 5].index.hour).mean()
    prof_pz = sistem[y.index.day_of_week == 6].groupby(sistem[y.index.day_of_week == 6].index.hour).mean()
    eda["zirve_saat_is_gunu"] = int(prof_ig.idxmax())
    eda["zirve_payi_is_gunu"] = float(prof_ig.max() / prof_ig.sum())
    gs = gunluk.sum(axis=1, min_count=1)
    gf = f.resample("D").max()
    ig_gun = (gs.index.day_of_week < 5) & (gf.resmi_tatil == 0)
    eda["tatil_etkisi"] = float(gs[gf.resmi_tatil == 1].mean() / gs[ig_gun].mean() - 1)
    eda["cumartesi_etkisi"] = float(gs[(gs.index.day_of_week == 5) & (gf.resmi_tatil == 0)].mean() / gs[ig_gun].mean() - 1)
    eda["pazar_etkisi"] = float(gs[(gs.index.day_of_week == 6) & (gf.resmi_tatil == 0)].mean() / gs[ig_gun].mean() - 1)
    yag = f.yagis.resample("D").sum()
    eda["yagisli_gun_etkisi"] = float(gs[ig_gun & (yag > np.log1p(5) * 3)].mean() / gs[ig_gun & (yag == 0)].mean() - 1)
    (KOK / "outputs/eda.json").write_text(json.dumps(eda, ensure_ascii=False, indent=1))

    # Şekil 1: günlük toplam zaman serisi (sistem) + bölmeler
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(gs.index, gs.values / 1e6, color="#264653", lw=0.9)
    renk = {"egitim": "#2a9d8f", "dogrulama": "#e9c46a", "test": "#e76f51"}
    adlar = {"egitim": "Eğitim", "dogrulama": "Doğrulama", "test": "Test"}
    for b, (a, c) in BOLMELER.items():
        ax.axvspan(pd.Timestamp(a), min(pd.Timestamp(c), gs.index[-1]), color=renk[b], alpha=0.12, label=adlar[b])
    ax.set_ylabel("Günlük geçiş (milyon)"); ax.set_title(f"{len(v.hatlar)} raylı hattın günlük toplam turnike geçişi")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout(); fig.savefig(SEK / "eda_gunluk_seri.png"); plt.close(fig)

    # Şekil 2: saatlik profil
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for p, ad, r in [(prof_ig, "İş günü", "#264653"), (prof_ct, "Cumartesi", "#e9c46a"), (prof_pz, "Pazar", "#e76f51")]:
        ax.plot(p.index, p.values / 1e3, lw=2.2, label=ad, color=r)
    ax.set_xlabel("Saat"); ax.set_ylabel("Ortalama geçiş (bin)"); ax.set_xticks(range(0, 24, 3))
    ax.legend(frameon=False); ax.set_title("Günün saatine göre yolcu profili")
    fig.tight_layout(); fig.savefig(SEK / "eda_saatlik_profil.png"); plt.close(fig)

    # Şekil 3: hat payları
    fig, ax = plt.subplots(figsize=(7, 3.6))
    hg = pd.Series(eda["hat_gunluk_ortalama"]).sort_values()
    ax.barh(hg.index, hg.values / 1e3, color="#2a9d8f")
    ax.set_xlabel("Günlük ortalama geçiş (bin)"); ax.set_title("Hatlara göre yolcu yükü")
    fig.tight_layout(); fig.savefig(SEK / "eda_hatlar.png"); plt.close(fig)
    print(json.dumps({k: eda[k] for k in ["donem", "hat_sayisi", "ornek_sayisi", "tatil_etkisi", "cumartesi_etkisi", "pazar_etkisi", "yagisli_gun_etkisi", "zirve_saat_is_gunu"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
