"""Tüm modellerin test tahminlerini değerlendirir: metrik tabloları, hata analizi, grafikler.
Çıktı: outputs/metrics.json, outputs/sekiller/*.png
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from veri import H, yukle

KOK = Path(__file__).resolve().parents[1]
CIK = KOK / "outputs"
SEK = CIK / "sekiller"
AD = {"mevsimsel_naif": "Mevsimsel naif", "tarihsel_ort": "Tarihsel ortalama", "gbm": "Gradient boosting",
      "mlp": "MLP", "lstm": "LSTM Seq2Seq + dikkat", "transformer": "Transformer"}
RENK = {"mevsimsel_naif": "#9aa0a6", "tarihsel_ort": "#c4b49a", "gbm": "#8a6d3b", "mlp": "#5b8def",
        "lstm": "#2a9d8f", "transformer": "#e76f51"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def metrikler(p, g):
    e = p - g
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "WAPE": float(np.abs(e).sum() / g.sum())}


def yukle_tahminler():
    gruplar = defaultdict(list)
    for f in sorted((CIK / "tahminler").glob("*.npz")):
        m = re.match(r"(.+?)_s(\d+)$", f.stem)
        anahtar = m.group(1) if m else f.stem
        gruplar[anahtar].append(dict(np.load(f)))
    return gruplar


def ozet(liste, maske_f=None):
    vals = []
    for d in liste:
        p, g = d["tahmin"], d["gercek"]
        if maske_f is not None:
            m = maske_f(d)
            p, g = p[m], g[m]
        vals.append(metrikler(p, g))
    return {k: {"ort": float(np.mean([v[k] for v in vals])), "std": float(np.std([v[k] for v in vals])), "n_tohum": len(vals)}
            for k in vals[0]}


def main():
    SEK.mkdir(parents=True, exist_ok=True)
    v = yukle()
    G = yukle_tahminler()
    sira = [k for k in AD if k in G] + sorted(k for k in G if k not in AD)
    z = v.zaman
    gun = pd.DataFrame({"tarih": z.normalize()})
    f = pd.DataFrame(v.x, columns=v.ozellik_adlari, index=z)

    def ufuk_zaman(d):
        return d["t"][:, None] + np.arange(H)[None]

    # segment maskeleri (ufuk saatine göre)
    tatil = (f.resmi_tatil.values > 0) | (f.arife.values > 0)
    zirve = np.isin(z.hour.values, [7, 8, 9, 17, 18, 19])
    hafta_sonu = z.day_of_week.values >= 5
    yagisli = f.yagis.values > np.log1p(1.0)
    segment = {
        "Tümü": None,
        "Normal iş günü": lambda d: ~tatil[ufuk_zaman(d)] & ~hafta_sonu[ufuk_zaman(d)],
        "Hafta sonu": lambda d: hafta_sonu[ufuk_zaman(d)] & ~tatil[ufuk_zaman(d)],
        "Resmi tatil / arife": lambda d: tatil[ufuk_zaman(d)],
        "Zirve saat (07-09, 17-19)": lambda d: zirve[ufuk_zaman(d)],
        "Yağışlı saat (>1 mm)": lambda d: yagisli[ufuk_zaman(d)],
    }

    sonuc = {"hatlar": v.hatlar, "test_donemi": [str(z[min(d["t"].min() for d in G[sira[0]])]),
                                                   str(z[max(d["t"].max() for d in G[sira[0]]) + H - 1])],
             "genel": {}, "segment": {}, "hat_wape": {}, "ufuk_wape": {}, "egitim": {}}
    for k in sira:
        sonuc["genel"][k] = ozet(G[k])
        sonuc["segment"][k] = {s: ozet(G[k], mf)["WAPE"] for s, mf in segment.items()}
        sonuc["hat_wape"][k] = {h: ozet(G[k], lambda d, i=i: np.broadcast_to((d["hat"] == i)[:, None], d["tahmin"].shape))["WAPE"]["ort"]
                                for i, h in enumerate(v.hatlar)}
        sonuc["ufuk_wape"][k] = [float(np.mean([np.abs(d["tahmin"][:, j] - d["gercek"][:, j]).sum() / d["gercek"][:, j].sum() for d in G[k]]))
                                 for j in range(H)]
    for f_ in sorted((CIK / "egitim").glob("*.json")):
        e = json.loads(f_.read_text())
        sonuc["egitim"][f_.stem] = {k: e[k] for k in ["model", "tohum", "lr", "parametre", "ozellik_yok", "en_iyi_dogrulama_wape", "test_wape"]} | {
            "epok": len(e["gecmis"]), "sure_sn": sum(x["sure_sn"] for x in e["gecmis"])}

    # --- Günlük toplam hatası (planlama için): 00:00 başlangıçlı tahminler ---
    gunluk = {}
    for k in sira:
        vals = []
        for d in G[k]:
            m = z[d["t"]].hour == 0
            ps, gs = d["tahmin"][m].sum(1), d["gercek"][m].sum(1)
            vals.append(float(np.abs(ps - gs).sum() / gs.sum()))
        gunluk[k] = {"ort": float(np.mean(vals)), "std": float(np.std(vals))}
    sonuc["gunluk_toplam_wape"] = gunluk

    # --- En kötü günler (en iyi derin model için hata analizi) ---
    derin = [k for k in ["transformer", "lstm", "mlp"] if k in G]
    en_iyi = min(derin, key=lambda k: sonuc["genel"][k]["WAPE"]["ort"]) if derin else sira[0]
    sonuc["en_iyi_model"] = en_iyi
    d = G[en_iyi][0]
    m = z[d["t"]].hour == 0
    tarih = z[d["t"][m]].normalize()
    hata = pd.DataFrame({"tarih": tarih, "mutlak": np.abs(d["tahmin"][m] - d["gercek"][m]).sum(1), "gercek": d["gercek"][m].sum(1)})
    gunh = hata.groupby("tarih").sum()
    gunh["wape"] = gunh.mutlak / gunh.gercek
    from takvim import tatil_tablosu
    tt = tatil_tablosu().set_index("tarih")
    kotu = gunh.sort_values("wape", ascending=False).head(10)
    sonuc["en_kotu_gunler"] = [{"tarih": str(t.date()), "gun": ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"][t.dayofweek],
                                "wape": float(r.wape), "tatil": tt.tatil_adi.get(t, "") or ("arife" if tt.arife.get(t, 0) else "")}
                               for t, r in kotu.iterrows()]

    (CIK / "metrics.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))

    # ================= Grafikler =================
    sira = [k for k in AD if k in G]  # grafiklerde yalnız ana modeller (ablasyonlar metrics.json'da)
    # 1) Model karşılaştırma çubuk
    fig, ax = plt.subplots(figsize=(8, 4))
    ws = [sonuc["genel"][k]["WAPE"]["ort"] * 100 for k in sira]
    ss = [sonuc["genel"][k]["WAPE"]["std"] * 100 for k in sira]
    ax.barh([AD.get(k, k) for k in sira], ws, xerr=ss, color=[RENK.get(k, "#777") for k in sira])
    for i, w in enumerate(ws):
        ax.text(w + 0.2, i, f"%{w:.1f}", va="center")
    ax.invert_yaxis(); ax.set_xlabel("Test WAPE (%) — düşük daha iyi"); ax.set_title("24 saat ileri tahmin hatası")
    fig.tight_layout(); fig.savefig(SEK / "model_karsilastirma.png"); plt.close(fig)

    # 2) Ufuk eğrisi
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in sira:
        ax.plot(range(1, H + 1), np.array(sonuc["ufuk_wape"][k]) * 100, label=AD.get(k, k), color=RENK.get(k), lw=2)
    ax.set_xlabel("Tahmin ufku (saat)"); ax.set_ylabel("WAPE (%)"); ax.legend(fontsize=9, frameon=False)
    ax.set_title("Ufka göre hata")
    fig.tight_layout(); fig.savefig(SEK / "ufuk_hatasi.png"); plt.close(fig)

    # 3) Kayıp eğrileri (tohum 0)
    fig, axs = plt.subplots(1, max(len(derin), 1), figsize=(4.2 * max(len(derin), 1), 3.4), squeeze=False)
    for ax, k in zip(axs[0], derin):
        p = CIK / "egitim" / f"{k}_s0.json"
        if not p.exists():
            continue
        g = json.loads(p.read_text())["gecmis"]
        ax.plot([x["epok"] for x in g], [x["egitim_kaybi"] for x in g], label="eğitim", color="#264653", lw=2)
        ax.plot([x["epok"] for x in g], [x["dogrulama_kaybi"] for x in g], label="doğrulama", color="#e76f51", lw=2)
        ax.set_title(AD[k]); ax.set_xlabel("epok"); ax.set_ylabel("L1 kaybı (normalize)")
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(SEK / "kayip_egrileri.png"); plt.close(fig)

    # 4) Segment ısı tablosu
    seg = list(segment)
    M = np.array([[sonuc["segment"][k][s]["ort"] * 100 for s in seg] for k in sira])
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(sira) + 1.6))
    ax.imshow(M, cmap="Oranges", aspect="auto")
    ax.set_xticks(range(len(seg)), seg, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(sira)), [AD.get(k, k) for k in sira])
    for i in range(len(sira)):
        for j in range(len(seg)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9)
    ax.set_title("Duruma göre WAPE (%)")
    fig.tight_layout(); fig.savefig(SEK / "segment_hatasi.png"); plt.close(fig)

    # 5) Hat bazında
    fig, ax = plt.subplots(figsize=(9, 4))
    gen = [k for k in ["mevsimsel_naif", "gbm", en_iyi] if k in G]
    w = 0.8 / len(gen)
    for i, k in enumerate(gen):
        ax.bar(np.arange(len(v.hatlar)) + i * w, [sonuc["hat_wape"][k][h] * 100 for h in v.hatlar], w, label=AD.get(k, k), color=RENK.get(k))
    ax.set_xticks(np.arange(len(v.hatlar)) + w * (len(gen) - 1) / 2, v.hatlar)
    ax.set_ylabel("WAPE (%)"); ax.legend(frameon=False); ax.set_title("Hat bazında hata")
    fig.tight_layout(); fig.savefig(SEK / "hat_hatasi.png"); plt.close(fig)

    # 6) Örnek tahminler: bir normal hafta ve bayram haftası (Marmaray / ilk hat)
    def ornek(bas, dosya, baslik, hat=0):
        t0 = z.get_loc(pd.Timestamp(bas))
        fig, ax = plt.subplots(figsize=(11, 3.6))
        gercek = np.nan_to_num(v.y[t0:t0 + 7 * 24, hat])
        ax.plot(z[t0:t0 + 7 * 24], gercek, color="#222", lw=1.8, label="Gerçek")
        for k in [kk for kk in ["mevsimsel_naif", en_iyi] if kk in G]:
            d = G[k][0]
            sec = (d["hat"] == hat) & np.isin(d["t"], [t0 + 24 * i for i in range(7)])
            for j, i in enumerate(np.where(sec)[0]):
                ax.plot(z[d["t"][i]:d["t"][i] + H], d["tahmin"][i], color=RENK[k], lw=1.6, ls="--" if k == "mevsimsel_naif" else "-",
                        label=AD[k] if j == 0 else None)
        ax.set_title(baslik); ax.set_ylabel("Saatlik geçiş"); ax.legend(frameon=False, fontsize=9, ncol=3)
        fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(SEK / dosya); plt.close(fig)

    ornek("2024-03-04", "ornek_normal_hafta.png", f"{v.hatlar[0]} — normal hafta (4-10 Mart 2024), her gün 00:00'da 24 saat ileri tahmin")
    ornek("2024-04-08", "ornek_bayram_haftasi.png", f"{v.hatlar[0]} — Ramazan Bayramı haftası (8-14 Nisan 2024)")
    print(json.dumps({k: sonuc["genel"][k]["WAPE"] for k in sira}, indent=1))
    print("En kötü günler:", sonuc["en_kotu_gunler"][:5])


if __name__ == "__main__":
    main()
