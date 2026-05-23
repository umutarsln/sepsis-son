# Sepsis-Son Implementation Tracker

Bu dokuman, [`../PLAN_Genel.md`](../PLAN_Genel.md) baz alinarak implementasyon adimlarini takip etmek icin olusturulmustur. Faz bazli teknik detaylar [`phases/`](phases/) klasorunde tutulur.

## Kullanim Kurali

- Her faz icin sira zorunlu:
  1. Implementasyon
  2. Tez/rapor dokumantasyonu
  3. Grafik/diagram uretimi
- Her faz sonunda su cikti zorunludur:
  - `adim_X_YYYY-MM-DD/kod/` (veya paralel deneyler icin `adim_AX_YYYY-MM-DD/kod/`)
  - `adim_X_YYYY-MM-DD/rapor.md`
  - `adim_X_YYYY-MM-DD/grafik_diagramlar/`
  - `adim_X_YYYY-MM-DD/ciktilar/` (varsa: JSON/CSV ham sonuclar)
- Backend entegrasyon adimlari Faz 4, 5, 6, 7, 8'de mevcut; Faz 1, 2, 3, 9'da yok.
- Her fazin **detay dokumani** (`phases/faz_XX_detay.md`) calismadan **once** okunmalidir.
- Her faz basinda reuse karari zorunlu: `al-kullan` / `al-degistir-kullan` / `sifirdan yaz`.
- Karsilastirma adaleti icin tum deneyler ayni secili split uzerinde yurutulur.
- Kompaktlik ilkesi: minimum dosya, minimum adim, no over-engineering.

## Durum Anahtari

- `TODO`: Baslanmadi
- `IN_PROGRESS`: Devam ediyor
- `DONE`: Tamamlandi
- `BLOCKED`: Dis bagimlilik / karar bekliyor

---

## Global Takip Tablosu

| Faz | Baslik | Durum | Cikti Klasoru | Detay | Backend | Son Guncelleme | Not |
|---|---|---|---|---|---|---|---|
| 1 | Kapsam + altyapi + literatur ozeti | DONE | `adim_1_2026-05-07` | [faz_01](phases/faz_01_detay.md) | yok | 2026-05-07 | Ortam OK; reuse=14 kayit (6 al-degistir, 8 incelenecek); literatur=5 makale; ham PSV Faz 2'ye ertelendi |
| 2 | EDA | DONE | `adim_2_2026-05-07` | [faz_02](phases/faz_02_detay.md) | yok | 2026-05-07 | 40336 hasta (A:20336 B:20000); sepsis=%7.27; TS medyan=38h; 27 feature>%80 missing; 6 PNG + eda_summary.json |
| 3 | Preprocessing | DONE | `adim_3_2026-05-07` | [faz_03](phases/faz_03_detay.md) | yok | 2026-05-07 | train=28234 val=6051 test=6051; 18 feature; HorizonPos=%2.71; 94535 window (W=24,s=6); splits.json frozen |
| 4 | Baseline ML (5 model: LR/RF/XGB/GB/NB) | DONE | `adim_4_2026-05-07` | [faz_04](phases/faz_04_detay.md) | /predict/snapshot | 2026-05-07 | XGB best AUROC=0.822; GB AUROC=0.822; RF Brier=0.024 (iyi kal.); medyan lead=29-34h; 8 PNG; 5 pkl backend'e baglandi |
| 4.5 | Mevcut Tespit (h=0) + Horizon Karsilastirmasi | DONE | `adim_4_5_2026-05-07` | [faz_04_5](phases/faz_04_5_detay.md) | yok | 2026-05-08 | XGB h=0 AUROC=0.828 vs h=6=0.822; SMOTE+Optuna etki sinirli (hasta split); 6 PNG + enhanced JSON |
| 4.6 | h=6 Optuna Iyilestirmesi (early-detection uyarlamasi) | DONE | `adim_4_6_2026-05-20` | — | /predict/snapshot | 2026-05-20 | XGB AUROC 0.822→0.826; RF 0.798→0.815; SMOTE yok; backend pkl guncellendi; RF 883MB→5.6MB |
| 4.7 | Tahmin ufku genisletmesi (h=0 backend + h=24 ML) | DONE | `adim_4_7_2026-05-23` | — | /predict/snapshot/current, /horizon/24 | 2026-05-23 | h=0→current_*.pkl; h=24 XGB AUROC=0.819 AUPRC=0.275; 3-ufuk karsilastirma tablosu+PNG |
| 4.8 | Gercek saatlik seri DL demo | DONE | `adim_4_8_2026-05-23` | — | /patients/demo, /window+series | 2026-05-23 | 10 demo hasta parquet; GRU AUROC repeat 0.84→seri 0.92; frontend dl-pencere sparkline |
| 5 | DL (LSTM/GRU/BiGRU) + Window Inference | DONE | `adim_5_2026-05-08` | [faz_05](phases/faz_05_detay.md) | /predict/window | 2026-05-09 | 3 tier tamam; GRU thorough AUROC=0.841; LSTM peak standard=0.836; 8 PNG×3 tier; .pt+thresholds thorough |
| 6 | Transformer + Karsilastirma + Lead-time | DONE | `adim_6_2026-05-09` | [faz_06](phases/faz_06_detay.md) | /predict/window (4 model) | 2026-05-09 | Transformer quick AUROC=0.813 AUPRC=0.263 Sens=0.683; 9 model CSV; 4+2 PNG; transformer.pt+threshold backend |
| 7 | Explainability + Canli SHAP Top-5 | DONE | `adim_7_2026-05-09` | [faz_07](phases/faz_07_detay.md) | /predict/snapshot/explain + 2 GET artifact | 2026-05-09 | XGB SHAP top1=ICULOS(0.557); RF n=500; LR Independent masker; BiGRU/Transformer attention sum≈1; LIME TP/FP/FN; 4 PNG+2 attn PNG+3 HTML; whitelist 404 koruması |
| 7.5 | Gelistirme Deneyleri (Esik+Feature+Slope+Ensemble) | DONE | `adim_7_5_2026-05-10` | — | yok | 2026-05-10 | K1: F1-max +0.089 F1 (CI ortusmuyor, anlamli) / K2: 21f minimal etki (setB join %50 eksik) / K3: AUROC+0.002 slope / K4: weighted AUROC=0.842 AUPRC=0.287; rank-based AUPRC=0.294 |
| 8 | Kod Finalizasyonu + Tez Derleme | DONE | `adim_8_2026-05-10` | [faz_08](phases/faz_08_detay.md) | Swagger + e2e | 2026-05-10 | 13 endpoint (7 yeni); Swagger openapi_tags+json_schema_extra; 28 pytest PASS; lint OK; 70 PNG; THESIS_DOCUMENT.md 9 bolum |
| 9 | Teslim + Sunum | DONE | `adim_9_2026-05-19` | [faz_09](phases/faz_09_detay.md) | smoke checklist | 2026-05-19 | sunum.html + 8 PNG + executive_summary + smoke checklist; demo_akis mermaid |
| 10 | Yogunluk + IterativeImputer + SMOTETomek (v2 kolu) | DONE | `adim_10_2026-05-23` | — | opsiyonel `snapshot_smote_*` | 2026-05-23 | 20 ozellik; frozen split Adim10 kopyasi; ana 18f pipeline degismez |

## A Serisi — Paralel Deneyler (Ana 9 Fazdan Bagimsiz)

Bu satirlar **literatur / iyilestirme yan deneyleri** icindir (detay dokumanlari su an [`phases/parallel_future/`](phases/parallel_future/) altinda — henuz uygulanmadi). Ana frozen split (`splits.json`) korunur; her deney `phases/parallel_future/faz_A*_detay.md` ile planlanir; cikti klasoru `adim_A*_YYYY-MM-DD/`. **Backend** ve **Frontend** sutunlari yalnizca ilgili faz dokumanindaki **kosullu entegrasyon** kriterleri saglanirsa guncellenir.

| ID | Baslik | Durum | Cikti Klasoru | Detay | Backend (kosullu) | Frontend (kosullu) | Son Guncelleme | Kazanim Esigi (ozet) |
|---|---|---|---|---|---|---|---|---|
| A1 | Ozellik muhendisligi genisletme (18f → 24–32f) | TODO | `adim_A1_YYYY-MM-DD` | [faz_A1](phases/parallel_future/faz_A1_detay.md) | `GET /models/descriptors` + `POST /predict/snapshot?version=extended` | Simulator toggle "Genisletilmis ozellikler" | - | Test AUROC > baseline +0.003 |
| A2 | ML kalibrasyon (isotonic/sigmoid) | TODO | `adim_A2_YYYY-MM-DD` | [faz_A2](phases/parallel_future/faz_A2_detay.md) | `calibrated_probability` alani + kalibre `.pkl` | Simulator ham vs kalibre risk notu | - | XGB Brier >%10 iyilesme veya ECE < 0.05 |
| A3 | Set-B dis dogrulama (SetA egit/SetB test) | TODO | `adim_A3_YYYY-MM-DD` | [faz_A3](phases/parallel_future/faz_A3_detay.md) | Yok (opsiyonel statik JSON artifact) | Opsiyonel `/dogrulama` veya aciklanabilirlik tablosu | - | Raporlama (esik yok) |
| A4 | Transformer standard/thorough egitim | TODO | `adim_A4_YYYY-MM-DD` | [faz_A4](phases/parallel_future/faz_A4_detay.md) | `transformer.pt` + `window_thresholds.json` | Opsiyonel "Transformer v2" badge | - | Test AUROC > 0.825 |
| A5 | DL focal loss (GRU) | TODO | `adim_A5_YYYY-MM-DD` | [faz_A5](phases/parallel_future/faz_A5_detay.md) | `gru.pt` + `window_thresholds.json` | Opsiyonel "GRU focal" badge | - | Test AUPRC > baseline +0.010 |

**Not:** `adim_A*` klasor adlari mevcut **adim_9** (Teslim) ile cakismaz.

---

## Sadelestirme Karari (PLAN_Genel.md ile uyumlu)

Proje aim'i (5 madde) baz alinarak su bilesenler kapsam disinda tutuldu:

- **Cikarilan fazlar**:
  - GA/PSO optimizasyon (eski Faz 9)
  - Kalibrasyon + DCA + PR-CI + stabilite (eski Faz 10)
- **Cikarilan deneyler (ana plan)**: LightGBM, CatBoost, Stacking, SMOTE (ana Faz 4’te yoktur; paralel olarak **Adim10** ile `imblearn SMOTETomek` denebilir)
- **Cikarilan**: GridSearchCV genel kullanimi (sadece XGBoost icin minimal grid kalir)
- **Birlestirilen**: Eski Faz 1 + Faz 2 → yeni Faz 1
- **Veri seti**: PhysioNet 2019 (sadece)
- **Model seti**: 5 ML + 3 DL + 1 Transformer = **9 model**

---

## Faz Bazli Ayrintili Checklist

> Not: Her maddede "Durum" alanini elle guncelleyin. Teknik detaylar icin ilgili `phases/faz_XX_detay.md` dosyasina basvurun.

### Faz 1 — Kapsam + Altyapi + Literatur Ozeti

| Madde | Durum | Aciklama |
|---|---|---|
| 1.1 Implementasyon | TODO | Ortam, repo, paketler, PSV varlik kontrolu |
| 1.2 Tez dokumantasyonu | TODO | Problem tanimi, motivasyon, hedefler + 5-makale ozeti |
| 1.3 Grafik/diagram | TODO | Mimari semasi, Gantt, tez akis semasi |
| 1.4 Backend entegrasyon | TODO | (Bu fazda backend degisikligi yok) |
| 1.5 Faz ciktilari dogrulama | TODO | `kod/`, `rapor.md`, `grafik_diagramlar/` |

### Faz 2 — EDA

| Madde | Durum | Aciklama |
|---|---|---|
| 2.1 Implementasyon | TODO | `src.data.eda.run_eda` ile eksik veri / ts uzunluk / label dengesi |
| 2.2 Tez dokumantasyonu | TODO | Dataset Description + kisitlar |
| 2.3 Grafik/diagram | TODO | 6 grafik: missing heatmap, missing bar, length dist, label balance, vital boxplot, lab boxplot |
| 2.4 Backend entegrasyon | TODO | (Bu fazda backend degisikligi yok) |
| 2.5 Faz ciktilari dogrulama | TODO | + `ciktilar/eda_summary.json` |

### Faz 3 — Preprocessing

| Madde | Durum | Aciklama |
|---|---|---|
| 3.1 Implementasyon | TODO | 8-adimli pipeline (ffill + log1p + scaler + horizon=6 + split + windowing) |
| 3.2 Tez dokumantasyonu | TODO | Methodology — Data Preprocessing + leakage onleme |
| 3.3 Grafik/diagram | TODO | Pipeline akis (mermaid), before/after dist x3, train/val/test split bar |
| 3.4 Backend entegrasyon | TODO | (Bu fazda backend degisikligi yok; `feature_stats.json` Faz 4'te baglanir) |
| 3.5 Faz ciktilari dogrulama | TODO | + `ciktilar/processed_setAB.csv`, `splits.json`, `feature_stats.json` |

### Faz 4 — Baseline ML (5 model)

| Madde | Durum | Aciklama |
|---|---|---|
| 4.1 Implementasyon | DONE | LR, RF, XGB(max_depth=4,lr=0.05), GB, NB; scale_pos_weight=35.89 |
| 4.2 Tez dokumantasyonu | DONE | rapor.md 6 bolum dolu; karsilastirma tablosu + lead-time |
| 4.3 Grafik/diagram | DONE | 8 PNG: roc, pr, metric_bar, lead_time, xgb_grid, calibration, feature_importance, confusion_matrix |
| 4.4 Backend entegrasyon | DONE | 5 pkl + snapshot_thresholds.json; inference_registry gercek modele yukseltildi |
| 4.5 Faz ciktilari dogrulama | DONE | metrics_5_models.json + xgb_best_params.json + lead_time_summary.csv mevcut |

### Faz 4.5 — Mevcut Tespit (h=0) + Horizon Karsilastirmasi

| Madde | Durum | Aciklama |
|---|---|---|
| 4.5.1 Implementasyon | DONE | SepsisLabel hedefli 5 model; XGB Faz 4 best params; backend pkl yok |
| 4.5.2 Tez dokumantasyonu | DONE | rapor.md dolu; h=0 vs h=6 karsilastirma tablosu + metodoloji analizi |
| 4.5.3 Grafik/diagram | DONE | 6 PNG + SMOTE+Optuna (technique_impact); horizon_comparison 3-yonlu |
| 4.5.4 Backend entegrasyon | DONE | Faz 4.7'de `current_*.pkl` + `/predict/snapshot/current` |
| 4.5.5 Faz ciktilari dogrulama | DONE | metrics_5_models_h0.json mevcut; XGB AUROC=0.828 |

**Ana bulgu**: h=0 vs h=6 AUROC farki ±0.006 — minimal. Asil fark metodoloji:
SMOTEENN + MICE imputation + Optuna arama sepsis-early-detection'i ~0.16 AUROC avantajli yapar.

### Faz 5 — DL (LSTM/GRU/BiGRU) + Window Inference

| Madde | Durum | Aciklama |
|---|---|---|
| 5.1 Implementasyon | DONE | Quick/standard/thorough `--profile`; hidden 64 veya 128; val/test CSV ile pencere |
| 5.2 Tez dokumantasyonu | DONE | rapor.md: 3-tier + ozet tablo, attention, backend esik guncellemesi |
| 5.3 Grafik/diagram | DONE | Her tier 8 PNG (`quick/`, `standard/`, `thorough/`) |
| 5.4 Backend entegrasyon | DONE | `POST /predict/window` + `_WINDOW_MODELS` + `WindowPrediction*` schema; curl 200 OK |
| 5.5 Faz ciktilari dogrulama | DONE | 3 .pt + metrics_dl.json + attention_weights_bigru.npz + window_thresholds.json |

**Quick**: LSTM/GRU AUROC=0.831, BiGRU=0.821.
**Standard**: LSTM/GRU AUROC=0.836, BiGRU=0.826.
**Thorough** (hidden=128): **GRU AUROC=0.841** (en iyi), LSTM=0.826, BiGRU=0.829.
Backend `.pt` ve `window_thresholds.json` thorough son kosuya gore guncel.

### Faz 6 — Transformer + Karsilastirma + Lead-time

| Madde | Durum | Aciklama |
|---|---|---|
| 6.1 Implementasyon | DONE | TemporalTransformer quick tier; AUROC=0.813 AUPRC=0.263 Sens@Spec=0.85=0.683 |
| 6.2 Tez dokumantasyonu | DONE | rapor.md: 9-model karsilastirma tablosu, attention analizi, smoke test |
| 6.3 Grafik/diagram | DONE | 4+2 PNG: roc_overlay, pr_overlay, lead_time, attention_heatmap, train_curves, confusion_matrix |
| 6.4 Backend entegrasyon | DONE | `_TemporalTransformerModel` + hidden=128 duzeltme; /predict/window 4 model dondurdu |
| 6.5 Faz ciktilari dogrulama | DONE | transformer.pt + transformer_metrics.json + version_comparison_summary.csv (9 satir) mevcut |

**Quick tier**: Transformer AUROC=0.813, GRU (en iyi)=0.841. Sens@Spec=0.85=0.683 (en yuksek).
Backend `/predict/window` artik 4 DL modeli dondurur. Lead-time: ML 23-34h medyan.

### Faz 7 — Explainability + Canli SHAP Top-5

| Madde | Durum | Aciklama |
|---|---|---|
| 7.1 Implementasyon | DONE | XGB(232K)/RF(500)/LR(232K) SHAP; BiGRU+Transformer attention; LIME TP/FP/FN |
| 7.2 Tez dokumantasyonu | DONE | rapor.md: SHAP top-5, LIME tablo, attention analiz, backend notlari |
| 7.3 Grafik/diagram | DONE | 4 SHAP PNG + 2 attention PNG + 3 LIME HTML + feature_ranking_global.png |
| 7.4 Backend entegrasyon | DONE | `ShapContribution` schema; `/predict/snapshot/explain`; GET shap-summary/attention whitelist |
| 7.5 Faz ciktilari dogrulama | DONE | 3 SHAP JSON + attention_summary.json + lime_explanations.json; NaN=0; sum≈1.0 |
| 7.6 Frontend | DONE | api.ts: ShapContribution/SnapshotExplainResponse; simulator Acikla butonu; aciklanabilirlik SHAP+attn guncelleme |

### Faz 8 — Kod Finalizasyonu + Tez Derleme

| Madde | Durum | Aciklama |
|---|---|---|
| 8.1 Implementasyon | TODO | ruff/black, requirements_locked.txt, e2e smoke test (12 endpoint) |
| 8.2 Tez dokumantasyonu | TODO | THESIS_DOCUMENT.md tum bolumler entegrasyon |
| 8.3 Grafik/diagram | TODO | Tum PNG'ler 300dpi standart, `docs/thesis/figures/` altina kopyala |
| 8.4 Backend entegrasyon | TODO | `api/main.py` Swagger ornekleri + `inference_registry.load_all` smoke |
| 8.5 Faz ciktilari dogrulama | TODO | + `e2e_test_report.json`, `requirements_locked.txt` |

### Faz 9 — Teslim + Sunum

| Madde | Durum | Aciklama |
|---|---|---|
| 9.1 Implementasyon | DONE | `ciktilar/sunum.html` (Reveal.js, 15 slayt), `executive_summary.md`, demo akisi raporda |
| 9.2 Tez dokumantasyonu | DONE | Ek D (teslim paketi); Bolum 9 mevcut |
| 9.3 Grafik/diagram | DONE | `grafik_diagramlar/sunum_ana_grafikler/` 8 PNG + `demo_akis_diagrami.png` |
| 9.4 Backend entegrasyon | DONE | `ciktilar/backend_smoke_checklist.md`; `kod/run_demo_backend.sh` |
| 9.5 Faz ciktilari dogrulama | DONE | `rapor.md`, `lime_ornek_tp.html` (kopya); demo oncesi E2E tekrar kosulmali |

---

## Degisiklik Gunlugu

| Tarih | Guncelleyen | Degisiklik | Not |
|---|---|---|---|
| 2026-05-07 | - | Tracker olusturuldu | `PLAN_Genel.md` ile hizalandi |
| 2026-05-07 | - | Plan sadelestirildi (12 → 9 faz) | GA/PSO ve Kalibrasyon kaldirildi; ML model seti netlestirildi (5 model) |
| 2026-05-07 | - | Faz detay dosyalari eklendi | `phases/faz_01_detay.md` ... `faz_09_detay.md` |
| 2026-05-07 | - | Backend kapsami genisletildi | Faz 5: `/predict/window`, Faz 7: `shap_top5` (frontend demo icin) |
| 2026-05-10 | - | Faz 7.5 eklendi | Esik analizi (bootstrap CI+klinik maliyet), 21f/24f feature, isotonic ensemble — 5 script, 6 PNG, ozet CSV |
| 2026-05-10 | - | Faz 8 tamamlandi | 7 yeni endpoint (toplam 13); Swagger openapi_tags+json_schema_extra; 28 pytest PASS; lint OK; 70 PNG docs/thesis/; THESIS_DOCUMENT.md 9 bolum |
| 2026-05-13 | - | A Serisi paralel deney plani | faz_A1–faz_A5_detay.md + tracker tablosu; adim_A1–A5 klasor standardi |
| 2026-05-13 | - | A Serisi taslaklari `phases/parallel_future/` altina tasindi | Henuz uygulanmayacak planlama; tracker/README/AGENTS linkleri guncellendi |
| 2026-05-23 | - | **Adim10** (v2 preprocessing + SMOTETomek ML) | Ana 18f/split degismez; [`adim_10_2026-05-23/rapor.md`](adim_10_2026-05-23/rapor.md); `imbalanced-learn` `backend/requirements.txt` |
