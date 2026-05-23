# Faz 4.7 — Tahmin Ufku Genisletmesi (h=0 backend + h=24 ML)

**Tarih:** 2026-05-23  
**Klasor:** `adim_4_7_2026-05-23/`

## Ozet

Faz 4.5'teki **h=0 (anlik SepsisLabel)** modelleri backend'e alindi. **h=24** ufku icin mevcut preprocessing ciktisi (`data/processed/h24/`) kullanilarak 5 ML model egitildi ve backend'e yazildi. Uc ufuk karsilastirma tablosu ve grafikleri uretildi.

## Veri

| Ufuk | CSV | Pozitif oran (train) | Etiket |
|------|-----|----------------------|--------|
| h=0 | `data/processed/processed_setAB.csv` | ~1.8% | `SepsisLabel` |
| h=6 | ayni (HorizonLabel h=6) | ~2.7% | `HorizonLabel` |
| h=24 | `data/processed/h24/processed_setAB.csv` | ~4.8% | `HorizonLabel` |

> Not: h=24 preprocessing Faz 3'te `run_preprocessing.py --horizon 24` ile uretilmisti; Faz 3 raporu yalnizca h=6'yi dokumante ediyordu. AGENTS.md bu gercekle guncellendi.

## Test Metrikleri (XGBoost)

| Ufuk | AUROC | AUPRC | F1 |
|------|-------|-------|-----|
| h=0 (anlik) | 0.828 | 0.136 | 0.128 |
| h=6 (6s erken) | 0.826 | 0.180 | 0.178 |
| h=24 (24s erken) | 0.819 | 0.275 | 0.273 |

**Yorum:** Ufuk uzadikca AUROC hafif duser (~0.01) ancak **AUPRC belirgin artar** (h=24'te 0.275) cunku pozitif sinif orani yuksektir (%4.8 vs %2.7). Erken uyari (h=6) ile anlik tespit (h=0) AUROC acisindan benzer; klinik secim ufka gore yapilmalidir.

## Backend

| Ufuk | pkl oneki | Endpoint |
|------|-----------|----------|
| h=6 | `snapshot_*` | `POST /predict/snapshot` (varsayilan) |
| h=0 | `current_*` | `POST /predict/snapshot/current` |
| h=24 | `horizon24_*` | `POST /predict/snapshot/horizon/24` |

Threshold dosyalari: `current_thresholds.json`, `snapshot_thresholds.json`, `horizon24_thresholds.json`

## Ciktilar

- `ciktilar/metrics_h0.json`, `metrics_h24.json`
- `ciktilar/horizon_comparison.md`
- `grafik_diagramlar/horizon_compare_xgb.png`, `horizon_compare_all_models.png`
- `backend/artifacts/models/current_*.pkl`, `horizon24_*.pkl`

## Komutlar

```bash
cd adim_4_7_2026-05-23/kod
python train_horizon_models.py --horizon 0
python train_horizon_models.py --horizon 24
python compare_all_horizons.py
```
