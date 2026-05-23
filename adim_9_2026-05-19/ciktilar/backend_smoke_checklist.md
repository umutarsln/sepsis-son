# Backend ve Frontend Smoke Checklist — Demo gunu

Backend baslatmadan once ortam (macOS):

```bash
cd sepsis-son
chmod +x adim_9_2026-05-19/kod/run_demo_backend.sh
./adim_9_2026-05-19/kod/run_demo_backend.sh
```

veya esdeger:

```bash
cd sepsis-son/backend
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uvicorn app.main:app --port 8000
```

## Kontrol listesi

- [ ] `GET /health` → 200, `{"status":"ok",...}`
- [ ] `GET /models/descriptors` → 200, liste icinde 9 model tanımı
- [ ] `GET /preprocessing/feature-stats` → 200
- [ ] `GET /patients/presets` → 200
- [ ] `POST /predict/snapshot` → 200, 5 ML skoru (ornek: `adim_8` SAMPLE_SNAPSHOT)
- [ ] `POST /predict/snapshot/explain` → 200, SHAP alanı dolu
- [ ] `POST /predict/window` (`repeat_hours: 24`) → 200, 4 DL sonucu
- [ ] `GET /artifacts/shap-summary/xgboost` → 200
- [ ] `GET /artifacts/attention/bigru_attn` → 200
- [ ] `GET /artifacts/feature-ranking` → 200
- [ ] `GET /artifacts/lime` → 200
- [ ] `GET /artifacts/version-comparison` → 200
- [ ] `GET /artifacts/lead-time` → 200

**Otomatik tum endpoint:** backend ayaktayken:

```bash
cd sepsis-son/backend
python ../adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```

Beklenen: `ciktilar/e2e_test_report.json` icinde tum istekler basarili.

## Frontend

```bash
cd sepsis-son/frontend && npm run dev
```

- [ ] `http://localhost:3000` aciliyor
- [ ] `/simulator` — yuksek risk preset, slider ile risk ve **Top 5 Etken** guncelleniyor
- [ ] `/simulator` — DL pencere bolumu 4 model donduruyor
- [ ] `/aciklanabilirlik` — SHAP, attention, LIME embed yukleniyor
- [ ] `/modeller` — tablo / grafikler API ile uyumlu

## Demo on isitma

Ilk model yuklemesi ~500 ms olabilir; demo oncesi bir kez `/predict/snapshot` ve `/predict/window` cagirin.
