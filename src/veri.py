"""Pencereleme, bölme ve PyTorch veri kümesi.

Her örnek: bir hat + bir tahmin başlangıç saati t.
  geçmiş  : [t-L, t)   yolcu (seviye normalize) + özellikler
  gelecek : [t, t+H)   yalnız bilinen özellikler (takvim, hava) -> hedef: H saatlik yolcu

Seviye normalizasyonu (RevIN benzeri, Kim vd. 2022): pencere başına geçmişin ortalaması
ile bölünür. Böylece model hatlar arası ölçek farkını ve uzun dönem eğilimi değil,
günlük/haftalık örüntüyü öğrenir; tahmin aynı ölçekle geri çarpılır.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

KOK = Path(__file__).resolve().parents[1]
L, H = 168, 24  # 1 hafta geçmiş -> 24 saat ileri

# Kronolojik bölme (sızıntı yok): sınırlar tahmin başlangıç saatine göre
BOLMELER = {
    "egitim": ("2022-01-08", "2023-06-30 23:00"),
    "dogrulama": ("2023-07-01", "2023-12-31 23:00"),
    "test": ("2024-01-01", "2100-01-01"),
}


@dataclass
class Veri:
    zaman: pd.DatetimeIndex
    hatlar: list
    y: np.ndarray       # (T, N) ham geçiş sayısı, NaN = eksik
    x: np.ndarray       # (T, F) özellikler
    ozellik_adlari: list


def yukle() -> Veri:
    p = KOK / "data/processed"
    y = pd.read_parquet(p / "yolcu.parquet")
    f = pd.read_parquet(p / "ozellikler.parquet").reindex(y.index)
    return Veri(y.index, list(y.columns), y.values.astype(np.float32), f.values.astype(np.float32), list(f.columns))


def baslangiclar(v: Veri, bolme: str, adim: int = 1) -> np.ndarray:
    """Geçerli (hat, t) çiftleri: pencerede hiç NaN yok."""
    a, b = BOLMELER[bolme]
    idx = np.arange(L, len(v.zaman) - H + 1, adim)
    zt = v.zaman[idx]
    idx = idx[(zt >= pd.Timestamp(a)) & (zt <= pd.Timestamp(b))]
    nan = np.isnan(v.y).any(axis=1).astype(np.int32)
    kum = np.concatenate([[0], np.cumsum(nan)])
    temiz = (kum[idx + H] - kum[idx - L]) == 0
    idx = idx[temiz]
    return np.array([(n, t) for t in idx for n in range(len(v.hatlar))], dtype=np.int64)


class PencereVeri(Dataset):
    def __init__(self, v: Veri, ornekler: np.ndarray):
        self.v, self.o = v, ornekler
        self.y = torch.from_numpy(np.nan_to_num(v.y))
        self.x = torch.from_numpy(v.x)

    def __len__(self):
        return len(self.o)

    def __getitem__(self, i):
        n, t = self.o[i]
        gecmis = self.y[t - L:t, n]
        olcek = gecmis.mean().clamp(min=1.0)
        return {
            "hat": torch.tensor(n),
            "y_gecmis": gecmis / olcek,                 # (L,)
            "x_gecmis": self.x[t - L:t],                # (L, F)
            "x_gelecek": self.x[t:t + H],               # (H, F)
            "y_gelecek": self.y[t:t + H, n] / olcek,    # (H,)
            "y_hafta_once": self.y[t - L:t - L + H, n] / olcek,  # mevsimsel naif: 168 saat önce
            "olcek": olcek,
            "t": torch.tensor(t),
        }
