# Faz 4.8 — Gercek Saatlik Seri DL Demo

**Tarih:** 2026-05-23

## Ozet

Test setinden 5 sepsis + 5 non-sepsis hasta secildi. Backend'e saatlik seri API'si eklendi; `/predict/window` artik `series` alani ile gercek 24 saatlik veriyi kabul ediyor. Frontend'de hasta secici + sparkline + repeat/seri karsilastirmasi.

## API

| Endpoint | Aciklama |
|----------|----------|
| `GET /patients/demo` | 10 demo hasta listesi |
| `GET /patients/{id}/window?hours=24` | Son N saat klinik serisi |
| `POST /predict/window` | `series` varsa gercek seri; yoksa repeat |

## Degerlendirme (10 demo hasta)

| Model | Repeat AUROC | Series AUROC | Repeat Sens@85 | Series Sens@85 |
|-------|--------------|--------------|----------------|----------------|
| GRU | 0.840 | **0.920** | 0.200 | **0.800** |
| BiGRU+Attn | 0.880 | **1.000** | 0.400 | **1.000** |
| Transformer | 0.680 | **0.840** | 0.200 | 0.400 |

Gercek saatlik seri, repeat moduna gore DL ayirt etme gucunu belirgin artiriyor.

## Dosyalar

- `backend/artifacts/demo/demo_patients.parquet`
- `backend/scripts/build_demo_patients.py`
- `backend/app/services/patient_store.py`
- `frontend/src/app/dl-pencere/page.tsx`

## Komutlar

```bash
cd sepsis-son/backend/scripts && python build_demo_patients.py
cd sepsis-son/adim_4_8_2026-05-23/kod && python eval_repeat_vs_series.py
```
