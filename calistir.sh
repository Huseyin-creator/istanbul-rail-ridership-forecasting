#!/usr/bin/env bash
# Baştan sona yeniden üretim: veri indirme -> hazırlama -> tabanlar -> 3 model × 3 tohum -> ablasyon -> değerlendirme
set -euo pipefail
cd "$(dirname "$0")/src"
uv run python 01_indir.py 202201
uv run python 02_hazirla.py
uv run python 02b_veri_analizi.py
uv run python 04_tabanlar.py
for m in mlp lstm transformer; do
  for s in 0 1 2; do uv run python 03_egit.py --model "$m" --tohum "$s"; done
done
# Ablasyon: hava ve takvim (tatil) özellikleri olmadan Transformer
uv run python 03_egit.py --model transformer --tohum 0 --ozellik_yok sicaklik,yagis --etiket _havasiz
uv run python 03_egit.py --model transformer --tohum 0 --ozellik_yok resmi_tatil,arife,okul_tatili --etiket _tatilsiz
uv run python 05_degerlendir.py
uv run python 06_rapor.py
