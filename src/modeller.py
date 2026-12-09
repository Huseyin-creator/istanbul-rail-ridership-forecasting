"""Karşılaştırılan derin öğrenme modelleri (hepsi global: tüm hatlar tek modelde, hat gömmesi ile).

1. MLP         : geçmiş + gelecek özellikler düzleştirilir (en basit derin taban)
2. LSTMSeq2Seq : LSTM kodlayıcı-çözücü + Luong (çarpımsal) dikkat (Sutskever 2014; Bahdanau 2015; Luong 2015)
3. Transformer : geçmiş ve gelecek saatler birer jeton; çözücüsüz kodlayıcı, gelecek
                 jetonlarının çıktısı tahmindir (Vaswani 2017; Lim 2021 TFT'deki
                 "bilinen gelecek girdileri" fikri)
Hepsi seviye-normalize hedefi tahmin eder; çıktı = artık + mevsimsel naif (bir hafta önce),
yani model "geçen haftaya göre fark"ı öğrenir. Bu, modeli sıfırdan örüntü öğrenmekten kurtarır.
"""
import math

import torch
import torch.nn as nn

from veri import H, L


class MLP(nn.Module):
    def __init__(self, n_hat, n_oz, gizli=512, hat_boyut=8, dropout=0.1):
        super().__init__()
        self.hat = nn.Embedding(n_hat, hat_boyut)
        g = L + L * n_oz + H * n_oz + hat_boyut
        self.ag = nn.Sequential(
            nn.Linear(g, gizli), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(gizli, gizli), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(gizli, H),
        )

    def forward(self, b):
        z = torch.cat([b["y_gecmis"], b["x_gecmis"].flatten(1), b["x_gelecek"].flatten(1), self.hat(b["hat"])], 1)
        return b["y_hafta_once"] + self.ag(z)


class LuongDikkat(nn.Module):
    """Çarpımsal (Luong "general") dikkat: skor = q^T W k.
    Toplamsal (Bahdanau) dikkat (B, H, L, d) boyutlu ara tensör ürettiği için 168 adımlık
    geçmişte bellek ~10 GB'a çıkıyordu; çarpımsal biçim yalnız (B, H, L) skor matrisi üretir."""
    def __init__(self, d):
        super().__init__()
        self.W = nn.Linear(d, d, bias=False)

    def forward(self, sorgu, anahtar):  # sorgu (B,H,d), anahtar (B,L,d)
        e = self.W(sorgu) @ anahtar.transpose(1, 2) / math.sqrt(sorgu.shape[-1])  # (B,H,L)
        a = e.softmax(-1)
        return a @ anahtar, a


class LSTMSeq2Seq(nn.Module):
    def __init__(self, n_hat, n_oz, gizli=128, katman=2, hat_boyut=8, dropout=0.1):
        super().__init__()
        self.hat = nn.Embedding(n_hat, hat_boyut)
        self.kodlayici = nn.LSTM(1 + n_oz + hat_boyut, gizli, katman, batch_first=True, dropout=dropout)
        self.cozucu = nn.LSTM(1 + n_oz + hat_boyut, gizli, katman, batch_first=True, dropout=dropout)
        self.dikkat = LuongDikkat(gizli)
        self.cikis = nn.Sequential(nn.Linear(2 * gizli, gizli), nn.GELU(), nn.Linear(gizli, 1))
        self.son_dikkat = None

    def forward(self, b):
        e = self.hat(b["hat"])
        eg = e.unsqueeze(1).expand(-1, L, -1)
        egl = e.unsqueeze(1).expand(-1, H, -1)
        kg = torch.cat([b["y_gecmis"].unsqueeze(-1), b["x_gecmis"], eg], -1)
        ko, durum = self.kodlayici(kg)
        # çözücü girdisi: bilinen gelecek özellikleri + geçen haftanın aynı saati (otoregresif değil -> hata birikmez)
        cg = torch.cat([b["y_hafta_once"].unsqueeze(-1), b["x_gelecek"], egl], -1)
        co, _ = self.cozucu(cg, durum)
        baglam, a = self.dikkat(co, ko)
        self.son_dikkat = a.detach()
        return b["y_hafta_once"] + self.cikis(torch.cat([co, baglam], -1)).squeeze(-1)


class Transformer(nn.Module):
    def __init__(self, n_hat, n_oz, d=96, bas=4, katman=3, ff=256, dropout=0.1):
        super().__init__()
        self.giris = nn.Linear(2 + n_oz, d)  # [yolcu, gelecek_mi, özellikler]
        self.hat = nn.Embedding(n_hat, d)
        self.konum = nn.Parameter(torch.randn(L + H, d) * 0.02)
        k = nn.TransformerEncoderLayer(d, bas, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.kodlayici = nn.TransformerEncoder(k, katman)
        self.cikis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, b):
        B = b["y_gecmis"].shape[0]
        dev = b["y_gecmis"].device
        yg = torch.cat([b["y_gecmis"], b["y_hafta_once"]], 1).unsqueeze(-1)  # gelecekte geçen haftanın değeri
        bayrak = torch.cat([torch.zeros(B, L, 1, device=dev), torch.ones(B, H, 1, device=dev)], 1)
        x = torch.cat([b["x_gecmis"], b["x_gelecek"]], 1)
        z = self.giris(torch.cat([yg, bayrak, x], -1)) + self.konum + self.hat(b["hat"]).unsqueeze(1)
        z = self.kodlayici(z)
        return b["y_hafta_once"] + self.cikis(z[:, L:]).squeeze(-1)


MODELLER = {"mlp": MLP, "lstm": LSTMSeq2Seq, "transformer": Transformer}


def parametre_sayisi(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
