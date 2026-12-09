"""Model eğitimi.

Kullanım: python 03_egit.py --model transformer --tohum 0
Çıktılar: outputs/modeller/<model>_s<tohum>.pt, outputs/egitim/<model>_s<tohum>.json (epoch kayıpları),
          outputs/tahminler/<model>_s<tohum>.npz (test tahminleri, gerçek ölçekte)
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from modeller import MODELLER, parametre_sayisi
from veri import PencereVeri, baslangiclar, yukle

KOK = Path(__file__).resolve().parents[1]
CIK = KOK / "outputs"

VARSAYILAN = {  # doğrulama setinde küçük bir taramayla seçildi (bkz. rapor, Tablo 3)
    "mlp": {"lr": 1e-3},
    "lstm": {"lr": 1e-3},
    "transformer": {"lr": 5e-4},
}


def cihaz():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tasi(b, d):
    return {k: v.to(d) for k, v in b.items()}


@torch.no_grad()
def tahmin_et(model, yukleyici, d):
    model.eval()
    tah, ger, olc, hat, t = [], [], [], [], []
    for b in yukleyici:
        b = tasi(b, d)
        p = model(b)
        tah.append((p.clamp(min=0) * b["olcek"][:, None]).cpu())
        ger.append((b["y_gelecek"] * b["olcek"][:, None]).cpu())
        hat.append(b["hat"].cpu()); t.append(b["t"].cpu())
    return torch.cat(tah).numpy(), torch.cat(ger).numpy(), torch.cat(hat).numpy(), torch.cat(t).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELLER))
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--epok", type=int, default=15)
    ap.add_argument("--sabir", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--ozellik_yok", default="", help="ablasyon: virgülle özellik adları sıfırlanır, ör. sicaklik,yagis")
    ap.add_argument("--etiket", default="")
    a = ap.parse_args()

    torch.manual_seed(a.tohum); np.random.seed(a.tohum); random.seed(a.tohum)
    d = cihaz()
    v = yukle()
    if a.ozellik_yok:
        for ad in a.ozellik_yok.split(","):
            v.x[:, v.ozellik_adlari.index(ad)] = 0.0
    tr = PencereVeri(v, baslangiclar(v, "egitim", adim=2))  # saatlik başlangıçlar çok benzer; 2 saatte bir
    va = PencereVeri(v, baslangiclar(v, "dogrulama", adim=2))
    te = PencereVeri(v, baslangiclar(v, "test"))
    dl = lambda ds, k: DataLoader(ds, batch_size=a.batch if k else 1024, shuffle=k, num_workers=0, drop_last=k)
    ytr, yva, yte = dl(tr, True), dl(va, False), dl(te, False)

    model = MODELLER[a.model](len(v.hatlar), v.x.shape[1]).to(d)
    lr = a.lr or VARSAYILAN[a.model]["lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    toplam = a.epok * len(ytr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, toplam) / toplam)))
    kayip_f = torch.nn.L1Loss()

    ad = f"{a.model}{a.etiket}_s{a.tohum}"
    for k in ["modeller", "egitim", "tahminler"]:
        (CIK / k).mkdir(parents=True, exist_ok=True)
    print(f"{ad}: {parametre_sayisi(model):,} parametre | eğitim {len(tr):,} doğrulama {len(va):,} test {len(te):,} örnek | {d}", flush=True)

    gecmis, en_iyi, bekle = [], float("inf"), 0
    for ep in range(1, a.epok + 1):
        model.train(); t0 = time.time(); top, n = 0.0, 0
        for b in ytr:
            b = tasi(b, d)
            kayip = kayip_f(model(b), b["y_gelecek"])
            opt.zero_grad(set_to_none=True); kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            top += kayip.item() * len(b["hat"]); n += len(b["hat"])
        p, g, _, _ = tahmin_et(model, yva, d)
        va_mae = float(np.abs(p - g).mean()); va_wape = float(np.abs(p - g).sum() / g.sum())
        # doğrulama kaybı da aynı (normalize) ölçekte: L1
        model.eval()
        with torch.no_grad():
            vk, vn = 0.0, 0
            for b in yva:
                b = tasi(b, d); vk += kayip_f(model(b), b["y_gelecek"]).item() * len(b["hat"]); vn += len(b["hat"])
        gecmis.append({"epok": ep, "egitim_kaybi": top / n, "dogrulama_kaybi": vk / vn, "dogrulama_mae": va_mae,
                       "dogrulama_wape": va_wape, "sure_sn": round(time.time() - t0, 1)})
        print(f"  epok {ep:2d}  eğitim {top/n:.4f}  doğrulama {vk/vn:.4f}  WAPE {va_wape:.4f}  ({time.time()-t0:.0f} sn)", flush=True)
        if va_wape < en_iyi - 1e-4:
            en_iyi, bekle = va_wape, 0
            torch.save(model.state_dict(), CIK / "modeller" / f"{ad}.pt")
        else:
            bekle += 1
            if bekle >= a.sabir:
                print("  erken durdurma", flush=True); break

    model.load_state_dict(torch.load(CIK / "modeller" / f"{ad}.pt", map_location=d))
    p, g, h, t = tahmin_et(model, yte, d)
    np.savez_compressed(CIK / "tahminler" / f"{ad}.npz", tahmin=p, gercek=g, hat=h, t=t)
    wape = float(np.abs(p - g).sum() / g.sum())
    (CIK / "egitim" / f"{ad}.json").write_text(json.dumps({
        "model": a.model, "tohum": a.tohum, "lr": lr, "batch": a.batch, "parametre": parametre_sayisi(model),
        "ozellik_yok": a.ozellik_yok, "en_iyi_dogrulama_wape": en_iyi, "test_wape": wape, "gecmis": gecmis,
    }, indent=1))
    print(f"{ad}: test WAPE {wape:.4f}", flush=True)


if __name__ == "__main__":
    main()
