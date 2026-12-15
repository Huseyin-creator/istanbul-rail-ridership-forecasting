"""Canlı demo: İstanbul raylı sistem saatlik yolcu tahmini.

Çalıştırma:  uv run python app.py   ->  http://127.0.0.1:7860
"""
import sys
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))
from modeller import MODELLER  # noqa: E402
from veri import BOLMELER, H, L, yukle  # noqa: E402

AD = {"transformer": "Transformer", "lstm": "LSTM Seq2Seq + dikkat", "mlp": "MLP"}
RENK = {"transformer": "#e76f51", "lstm": "#2a9d8f", "mlp": "#5b8def", "naif": "#9aa0a6"}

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


def sekil_tahmin(hat, gun, secilen):
    hat_i = V.hatlar.index(hat)
    t = V.zaman.get_loc(pd.Timestamp(gun))
    y = np.nan_to_num(V.y[:, hat_i])
    zg = V.zaman[t - 72:t]
    zf = V.zaman[t:t + H]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(zg, y[t - 72:t], color="#555", lw=1.5, label="Geçmiş (modelin gördüğü)")
    ax.plot(zf, y[t:t + H], color="#111", lw=2.4, label="Gerçek (modelden gizli)")
    satir = []
    naif = y[t - 168:t - 168 + H]
    ax.plot(zf, naif, color=RENK["naif"], ls="--", lw=1.5, label="Geçen hafta aynı gün")
    satir.append(["Geçen hafta aynı gün (taban)", f"{naif.sum():,.0f}", f"%{wape(naif, y[t:t+H]):.1f}"])
    for k in secilen:
        if k in MODEL:
            p = tahmin(k, hat_i, t)
            ax.plot(zf, p, color=RENK[k], lw=2.2, label=AD[k])
            satir.append([AD[k], f"{p.sum():,.0f}", f"%{wape(p, y[t:t+H]):.1f}"])
    satir.insert(0, ["Gerçek", f"{y[t:t+H].sum():,.0f}", "—"])
    ax.axvline(V.zaman[t], color="#999", lw=1)
    ax.set_ylabel("Saatlik turnike geçişi"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title(f"{hat} — {gun} ({['Pazartesi','Salı','Çarşamba','Perşembe','Cuma','Cumartesi','Pazar'][V.zaman[t].dayofweek]}) için 24 saat ileri tahmin")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.autofmt_xdate(); fig.tight_layout()
    return fig, pd.DataFrame(satir, columns=["Kaynak", "Günlük toplam", "WAPE"])


def sekil_senaryo(hat, gun, model, tatil, yagis_mm, sicaklik_fark):
    hat_i = V.hatlar.index(hat)
    t = V.zaman.get_loc(pd.Timestamp(gun))
    x = V.x.copy()
    s = slice(t, t + H)
    if tatil:
        x[s, OZ["resmi_tatil"]] = 1.0
    if yagis_mm > 0:
        x[s, OZ["yagis"]] = np.log1p(yagis_mm)
    x[s, OZ["sicaklik"]] += sicaklik_fark / 8.0
    p0, p1 = tahmin(model, hat_i, t), tahmin(model, hat_i, t, x)
    zf = V.zaman[s]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(zf, p0, color="#999", lw=2, label="Gerçek koşullarla tahmin")
    ax.plot(zf, p1, color=RENK[model], lw=2.4, label="Senaryo")
    ax.fill_between(zf, p0, p1, color=RENK[model], alpha=0.15)
    ax.set_ylabel("Saatlik turnike geçişi"); ax.legend(frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fark = 100 * (p1.sum() - p0.sum()) / max(p0.sum(), 1)
    ax.set_title(f"{AD[model]} — günlük toplam {p0.sum():,.0f} → {p1.sum():,.0f} ({fark:+.1f}%)")
    fig.autofmt_xdate(); fig.tight_layout()
    return fig


def sekil_dikkat(hat, gun):
    if "lstm" not in MODEL:
        return None
    hat_i = V.hatlar.index(hat)
    t = V.zaman.get_loc(pd.Timestamp(gun))
    b, _ = girdi(hat_i, t)
    with torch.no_grad():
        MODEL["lstm"](b)
    a = MODEL["lstm"].son_dikkat[0].numpy()  # (H, L)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.imshow(a, aspect="auto", cmap="magma", extent=[-L, 0, H - 0.5, -0.5])
    ax.set_xlabel("Geçmiş saat (0 = tahmin anı)"); ax.set_ylabel("Tahmin edilen saat")
    for d in range(-L, 1, 24):
        ax.axvline(d, color="white", lw=0.4, alpha=0.5)
    ax.set_title("LSTM dikkat ağırlıkları: her tahmin saati geçmiş haftanın hangi saatlerine bakıyor?")
    fig.tight_layout()
    return fig


with gr.Blocks(title="İstanbul Raylı Sistem Yolcu Tahmini") as demo:
    gr.Markdown("## İstanbul raylı sistem saatlik yolcu tahmini\nİBB Açık Veri, 2022-2024. Model son 7 günü görür, sonraki 24 saati tahmin eder. "
                "Tarihler eğitimde hiç görülmemiş **test dönemindendir**.")
    with gr.Row():
        hat = gr.Dropdown(V.hatlar, value=V.hatlar[0], label="Hat")
        gun = gr.Dropdown(GUNLER, value="2024-04-10" if "2024-04-10" in GUNLER else GUNLER[0], label="Tahmin günü (00:00'dan itibaren)")
    with gr.Tab("Tahmin"):
        sec = gr.CheckboxGroup([k for k in AD if k in MODEL], value=[k for k in AD if k in MODEL], label="Modeller")
        b1 = gr.Button("Tahmin et", variant="primary")
        g1 = gr.Plot(); t1 = gr.Dataframe(interactive=False)
        b1.click(sekil_tahmin, [hat, gun, sec], [g1, t1])
    with gr.Tab("Senaryo: ya ... olsaydı?"):
        with gr.Row():
            mdl = gr.Radio([k for k in AD if k in MODEL], value="lstm" if "lstm" in MODEL else next(iter(MODEL), None), label="Model")
            tat = gr.Checkbox(label="Bu gün resmi tatil olsun")
            yag = gr.Slider(0, 15, 0, step=0.5, label="Her saat yağış (mm)")
            sic = gr.Slider(-15, 15, 0, step=1, label="Sıcaklık farkı (°C)")
        b2 = gr.Button("Senaryoyu çalıştır", variant="primary"); g2 = gr.Plot()
        b2.click(sekil_senaryo, [hat, gun, mdl, tat, yag, sic], g2)
    with gr.Tab("Dikkat haritası"):
        b3 = gr.Button("Göster", variant="primary"); g3 = gr.Plot()
        b3.click(sekil_dikkat, [hat, gun], g3)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
