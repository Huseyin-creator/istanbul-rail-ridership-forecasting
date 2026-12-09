"""Derin olmayan karşılaştırma modelleri; test tahminlerini outputs/tahminler/ altına yazar.

- mevsimsel_naif : bir hafta önceki aynı saat (ulaşım literatüründe standart taban)
- tarihsel_ort   : eğitim dönemindeki (hat, haftanın günü, saat) ortalaması × pencere seviyesi
- gbm            : HistGradientBoosting (doğrudan çok ufuklu; ufuk bir özellik) — klasik ML tabanı
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from veri import H, L, PencereVeri, baslangiclar, yukle

KOK = Path(__file__).resolve().parents[1]
CIK = KOK / "outputs/tahminler"


def gercek_ve_olcek(v, o):
    y = np.nan_to_num(v.y)
    n, t = o[:, 0], o[:, 1]
    gec = y[t[:, None] + np.arange(-L, 0)[None], n[:, None]]
    olcek = np.maximum(gec.mean(1), 1.0)
    gel = y[t[:, None] + np.arange(H)[None], n[:, None]]
    return y, gec, gel, olcek


def tablo(v, o, y, gec, olcek):
    """Her (örnek, ufuk) için bir satır: normalize ölçekte özellikler."""
    n, t = o[:, 0], o[:, 1]
    hh = np.arange(H)
    hafta = y[t[:, None] + hh[None] - 168, n[:, None]] / olcek[:, None]
    iki_hafta = y[np.maximum(t[:, None] + hh[None] - 336, 0), n[:, None]] / olcek[:, None]
    son = gec[:, -1] / olcek
    son24 = gec[:, -24:].mean(1) / olcek
    x_gel = v.x[t[:, None] + hh[None]]  # (S,H,F)
    S = len(o)
    X = np.concatenate([
        hafta.reshape(-1, 1), iki_hafta.reshape(-1, 1),
        np.repeat(son, H)[:, None], np.repeat(son24, H)[:, None],
        np.tile(hh, S)[:, None], np.repeat(n, H)[:, None],
        x_gel.reshape(S * H, -1),
    ], 1)
    return X


def kaydet(ad, p, g, o):
    CIK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CIK / f"{ad}.npz", tahmin=p.astype(np.float32), gercek=g.astype(np.float32), hat=o[:, 0], t=o[:, 1])
    print(f"{ad}: test WAPE {np.abs(p - g).sum() / g.sum():.4f}")


def main():
    v = yukle()
    ote = baslangiclar(v, "test")
    y, gec, gel, olcek = gercek_ve_olcek(v, ote)
    n, t = ote[:, 0], ote[:, 1]

    kaydet("mevsimsel_naif", y[t[:, None] + np.arange(H)[None] - 168, n[:, None]], gel, ote)

    # tarihsel ortalama profili (eğitim dönemi), pencere seviyesine göre ölçeklenir
    otr = baslangiclar(v, "egitim")
    egitim_saatleri = np.unique(otr[:, 1])
    z = v.zaman
    prof = np.zeros((len(v.hatlar), 7, 24))
    for k in range(len(v.hatlar)):
        yy = y[egitim_saatleri, k] / np.maximum(
            np.array([y[s - L:s, k].mean() for s in egitim_saatleri]), 1.0)
        dw, hr = z[egitim_saatleri].day_of_week.values, z[egitim_saatleri].hour.values
        for d in range(7):
            for h in range(24):
                m = (dw == d) & (hr == h)
                prof[k, d, h] = yy[m].mean()
    ix = t[:, None] + np.arange(H)[None]
    dw_all, hr_all = np.asarray(z.day_of_week), np.asarray(z.hour)
    p = prof[n[:, None], dw_all[ix], hr_all[ix]] * olcek[:, None]
    kaydet("tarihsel_ort", p, gel, ote)

    # GBM
    otr = baslangiclar(v, "egitim", adim=3)
    ytr_, gtr, geltr, otr_olcek = gercek_ve_olcek(v, otr)
    Xtr = tablo(v, otr, ytr_, gtr, otr_olcek)
    Ytr = (geltr / otr_olcek[:, None]).reshape(-1)
    gbm = HistGradientBoostingRegressor(loss="absolute_error", max_iter=600, learning_rate=0.08,
                                        max_leaf_nodes=63, categorical_features=[5], random_state=0)
    gbm.fit(Xtr, Ytr)
    Xte = tablo(v, ote, y, gec, olcek)
    p = np.clip(gbm.predict(Xte).reshape(-1, H), 0, None) * olcek[:, None]
    kaydet("gbm", p, gel, ote)


if __name__ == "__main__":
    main()
