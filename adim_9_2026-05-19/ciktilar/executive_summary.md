# Executive Summary — Sepsis Erken Tahmin (PhysioNet 2019)

## Problem ve cozum

YBÜ zaman serisi verisinde sepsis riskinin erken ve aciklanabilir sekilde tahmini gerekmektedir. Bu calismada PhysioNet Challenge 2019 veri seti kullanilarak hasta bazli bolunmus veri uzerinde **5 makine ogrenmesi**, **3 derin ogrenme** ve **1 Temporal Transformer** modeli es zamanli karsilastirilmis; **FastAPI** backend ve **Next.js** frontend ile canli demo sunulmustur.

## Veri ve hedef

- **Veri:** PhysioNet 2019 (set A + B), hasta bazli train/val/test, horizon **h = 6 saat**.
- **Ozellik:** 18 klinik/temporal ozellik (on isleme + olcek standardizasyonu train-only).

## Model performansi (ozet)

| Aile | One gitilen model | Test AUROC (yaklasik) | Not |
|---|---|---|---|
| ML | XGBoost / Gradient Boosting | ~0.82 | Ana baseline snapshot |
| DL | GRU (thorough) | ~0.84 | En yuksek AUROC |
| Transformer | Temporal Transformer | ~0.81 | Yuksek Sens@Spec=0.85 |

**Lead-time:** ML/DL modelleri tipik olarak sepsis baslangicinden **~26–34 saat medyan** once uyari verebilmektedir (Faz 4–6 raporlari).

## Aciklanabilirlik ve urun

- **Global:** SHAP (XGB/RF/LR), ozellik siralamalari.
- **Yerel:** LIME (TP/FP/FN ornekleri).
- **Zaman ici:** BiGRU ve Transformer attention (24 saat).

**Frontend:** Snapshot (5 ML) + pencere (4 DL) + canli SHAP top-5; `/modeller` ile 9 model metrik ozeti.

## Kısıtlar (savunma sorulari icin)

- Tek veri seti (PhysioNet 2019); MIMIC dislanmistir (kapsam karari).
- GA/PSO, SMOTE, LightGBM/CatBoost kompaktlik nedeniyle plan disi birakilmistir.
- Kalibrasyon Derinlemesine ayri faz olarak planlanmamis (AGENTS.md).

## Teslim nesneleri

- Tez metni: `docs/thesis/THESIS_DOCUMENT.md`
- Sunum: `adim_9_2026-05-19/ciktilar/sunum.html` (Reveal.js)
- Demo checklist: `ciktilar/backend_smoke_checklist.md`
