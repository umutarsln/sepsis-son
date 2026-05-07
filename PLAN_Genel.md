# PLAN Genel Yol Haritasi

Bu dosya, proje takvimine gore implementasyon ve tez yazimi adimlarini birlestiren ana plandir. Her fazda su sira zorunludur:

1. Implementasyon (analiz/model/backend)
2. Teze eklenecek aciklama/rapor/analiz dokumani
3. Grafik/diagram/sekil uretimi

Faz bazli teknik detay icin [`sepsis-son/phases/`](sepsis-son/phases/) klasorune basvurun. Implementasyon takibi icin [`sepsis-son/IMPLEMENTATION_TRACKER.md`](sepsis-son/IMPLEMENTATION_TRACKER.md) kullanilir.

---

## Sadelestirme Karari

Proje aim'i (ICU time-series ingest + baseline ML/DL + AUROC/Sens/lead-time + interpretability + research-grade tool) baz alinarak orijinal 12-fazlik plan **9 faza** indirilmistir:

- **Cikarilan**: GA/PSO optimizasyon (eski Faz 9), Kalibrasyon + DCA + PR-CI + stabilite (eski Faz 10)
- **Cikarilan deneyler**: LightGBM, CatBoost, Stacking, SMOTE
- **GridSearchCV**: sadece XGBoost icin minimal grid (3×2=6 kombinasyon)
- **Birlestirilen**: Eski Faz 1 (Kapsam) + Faz 2 (Literatur) → Yeni Faz 1
- **Veri seti**: PhysioNet 2019 (sadece)
- **Model seti**: 5 ML (LR + RF + XGBoost + GradientBoosting + GaussianNB) + 3 DL (LSTM + GRU + BiGRU+Attention) + 1 Temporal Transformer = **9 model**

Backend entegrasyon (frontend demo amacli): Faz 4, 5, 6, 7, 8 (Faz 1, 2, 3, 9'da yok).

---

## 0) Ortak Klasor ve Cikti Standardi (Tum Fazlar Icin)

- Her fazda ciktilar tarihli klasor altina kaydedilir.
- Klasor isimlendirme formati: `adim_X_YYYY-MM-DD`
- Her adim klasoru altinda asagidaki yapi zorunludur:

```text
sepsis-son/adim_X_YYYY-MM-DD/
  kod/
    run_<faz_adi>.py
    config.yaml             # opsiyonel
  rapor.md
  grafik_diagramlar/
    <grafik>.png            # 300dpi
    <diagram>.mmd
    <diagram>.png
  ciktilar/                 # opsiyonel: JSON/CSV ham sonuclar
```

- `kod/`: ilgili fazin script/wrapper kodlari (sepsis-final kaynak kodlar referans alinir, kopya-uyarla politikasina gore sepsis-son icinde yeniden yazilir)
- `rapor.md`: 6-bolumlu Turkce rapor (Amac / Yontem / Bulgular / Sorunlar / Kararlar / Tezde Karsiligi)
- `grafik_diagramlar/`: tezde kullanilacak tum sekil ve tablolarin gorsel ciktisi (PNG 300dpi standart)
- `ciktilar/`: ham sayisal sonuclar (metrics JSON, summary CSV, model dosyalari `artifacts/models/` altina)

### Adim 1 Icin Kesin Cikti Kurali

Ilk adimin sonunda su klasor kesinlikle olusmus olmali:

```text
adim_1_YYYY-MM-DD/
  kod/
  rapor.md
  grafik_diagramlar/
```

---

## 1) Proje Kapsami, Altyapi ve Literatur Ozeti

(Eski Faz 1 + Faz 2 birlesik. Detay: [`sepsis-son/phases/faz_01_detay.md`](sepsis-son/phases/faz_01_detay.md))

### 1.1 Implementasyon
- PhysioNet 2019 dataset yapisini tanima (`data/raw/training_setA/B`)
- Python ortami kurulumu (`pandas`, `scikit-learn`, `xgboost`, `torch`, `shap`)
- GitHub repo duzeni ve mevcut `src/`, `experiments/`, `backend/`, `frontend/` klasor organizasyonu
- Tez kapsamina gore is paketleri ve kilometre taslari (9 faz)
- 5-6 anahtar makalenin toplanmasi (PhysioNet Challenge 2019, BiGRU+Attention, Transformer ICU, SHAP klinik, LSTM erken tahmin)

### 1.2 Tez Dokumantasyonu
- 9 bolumlu tez iskeleti olusturma
- Giris bolumu icin problem tanimi ve motivasyon metni
- Proje hedefleri, klinik etkisi ve basari metrikleri (AUROC + Sens@Spec=0.85 + Lead-time)
- Literature Review bolumunde 5-6 makale ozeti + research gap

### 1.3 Grafik/Diagram
- Sistem genel mimari semasi (PhysioNet PSV → Preprocessing → Model → Backend → Frontend)
- Proje zaman cizelgesi (Gantt benzeri)
- Tez bolum akis semasi

### 1.4 Backend Entegrasyon
- (Bu fazda backend degisikligi yok)
- Mevcut `backend/app/main.py` saglik kontrolu, `/health` endpoint smoke test

### 1.5 Faz Ciktisi
- `adim_1_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`

---

## 2) Veri Anlama ve Temel Istatistiksel Analiz (EDA)

(Detay: [`sepsis-son/phases/faz_02_detay.md`](sepsis-son/phases/faz_02_detay.md))

### 2.1 Implementasyon
- Vitals, laboratuvar, demografik degiskenlerin EDA analizi
- Eksik veri yuzdelerinin hesaplanmasi (`src.data.eda.analyze_missing_data`)
- Zaman serisi uzunluk dagilimlarinin incelenmesi
- Sepsis etiket taniminin dogrulanmasi (onset saati histogrami)
- IQR yontemi ile outlier tespiti

### 2.2 Tez Dokumantasyonu
- Dataset Description bolumunu yazma
- Veri kalitesi sorunlari ve kisitlari dokumantasyonu

### 2.3 Grafik/Diagram
- Eksik veri heatmap + bar chart
- Degisken dagilim histogram + boxplot (vital + lab ayri)
- Zaman serisi uzunluk dagilimi grafigi
- Sepsis etiket dengesi grafigi

### 2.4 Backend Entegrasyon
- (Bu fazda backend degisikligi yok)

### 2.5 Faz Ciktisi
- `adim_2_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/eda_summary.json`

---

## 3) Veri Onisleme Pipeline Kurulumu

(Detay: [`sepsis-son/phases/faz_03_detay.md`](sepsis-son/phases/faz_03_detay.md))

### 3.1 Implementasyon
- Yuksek missing (>%80) feature dusurme
- Forward fill (hasta bazli)
- log1p donusumu (laktat, kreatinin, WBC)
- StandardScaler (yalniz train uzerinde fit — leakage onleme)
- Horizon=6 saat once etiketleme (`experiments.common.create_horizon_labels`)
- Hasta bazli stratified train/val/test bolme (60/20/20)
- Windowing (W=24, stride=6) — DL icin

### 3.2 Tez Dokumantasyonu
- Methodology — Data Preprocessing bolumunu yazma
- Veri sizintisi (data leakage) onleme adimlarini aciklama

### 3.3 Grafik/Diagram
- Pipeline akis semasi (mermaid)
- Isleme oncesi/sonrasi dagilim karsilastirma grafikleri (HR, Temp, Lactate)
- Train/Val/Test bolumu hasta sayisi bar chart

### 3.4 Backend Entegrasyon
- (Bu fazda yeni endpoint yok)
- Faz 4'un kullanacagi sekilde `feature_stats.json` `artifacts/models/` altina kopyalanir

### 3.5 Faz Ciktisi
- `adim_3_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/{processed_setAB.csv, feature_stats.json, splits.json}`

---

## 4) Temel ML Modelleri ve Baseline (5 Model)

(Detay: [`sepsis-son/phases/faz_04_detay.md`](sepsis-son/phases/faz_04_detay.md))

### 4.1 Implementasyon
- 5 model: Logistic Regression + Random Forest + XGBoost + GradientBoosting + GaussianNB
- XGBoost icin minimal grid (`max_depth ∈ {4,6,8}`, `learning_rate ∈ {0.05, 0.1}` — toplam 6 kombinasyon)
- Patient-stratified 5-fold CV
- AUROC, AUPRC, Sensitivity@Spec=0.85, F1 hesaplama
- Lead-time analizi (h=6, threshold @ Spec=0.85)
- Snapshot threshold guncelleme (`scripts/build_snapshot_thresholds.py`)

### 4.2 Tez Dokumantasyonu
- Machine Learning Models bolumunu yazma
- 5-modelli sonuc tablosu ve karsilastirma metni

### 4.3 Grafik/Diagram
- ROC curve (5 egri overlay + CV mean ± std)
- Precision-Recall curve
- Model bazli metrik bar chart (AUROC, Sens@Spec=0.85, F1)
- Lead-time bar
- XGBoost grid heatmap (max_depth × lr)

### 4.4 Backend Entegrasyon
- En iyi 5 modelini `/predict/snapshot` endpoint'ine baglama (mevcut yapi)
- 5 yeni `.pkl` `artifacts/models/snapshot_<model>.pkl` olarak kaydedilir
- `snapshot_thresholds.json` Spec=0.85 thresholdlari ile guncellenir
- Tahmin sonucu + alert + thresholds donen API yanitt

### 4.5 Faz Ciktisi
- `adim_4_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/{metrics_5_models.json, xgb_best_params.json, lead_time_summary.csv}`

---

## 5) Derin Ogrenme Modelleri (LSTM/GRU/BiGRU) + Live Window Inference

(Detay: [`sepsis-son/phases/faz_05_detay.md`](sepsis-son/phases/faz_05_detay.md))

### 5.1 Implementasyon
- LSTM, GRU, BiGRU+Attention modellerini kurma (`src/models/rnn.py`)
- W=24 saat pencereleme
- Sabit hyperparametre: hidden=64, dropout=0.3, lr=1e-3, batch=64, class_weight aktif
- Early stopping (patience=5)
- Attention agirliklarinin kaydedilmesi (BiGRU)
- Overfitting analizi

### 5.2 Tez Dokumantasyonu
- Deep Learning Models bolumu
- Mimari secimlerinin gerekcelendirilmesi

### 5.3 Grafik/Diagram
- 3 model icin egitim/validasyon kayip + AUROC egrileri
- BiGRU 24-saat attention heatmap (1 hasta)
- 3 model icin confusion matrix
- DL metric karsilastirma bar chart

### 5.4 Backend Entegrasyon (Yeni)
- **`POST /predict/window`** endpoint (yeni)
  - Input: snapshot + opsiyonel `repeat_hours: int = 24`
  - Pipeline: snapshot → 18-feature → tile to `(1, 24, 18)` → DL inference
  - Output: 3 DL modeli risk + BiGRU attention agirliklari
- `backend/app/services/inference_registry.py::InferenceRegistry._WINDOW_MODELS` yeni lazy registry
- `backend/app/schemas.py`: `WindowPredictionRequest`, `WindowPredictionResponse`, `WindowModelResult`
- Frontend: `/simulator` sayfasina "Pencere Tabanli (DL)" bolumu

### 5.5 Faz Ciktisi
- `adim_5_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/{metrics_dl.json, attention_weights_bigru.npz}`, `artifacts/models/{lstm.pt, gru.pt, bigru_attn.pt}`

---

## 6) Transformer + Karsilastirma + Lead-time

(Detay: [`sepsis-son/phases/faz_06_detay.md`](sepsis-son/phases/faz_06_detay.md))

### 6.1 Implementasyon
- Temporal Transformer modeli (`src/models/transformer.py`)
- Sabit konfig: `d_model=128, nhead=4, num_layers=2, dropout=0.2, PE=on`
- Sequence-to-label yaklasimi
- ML (5) + DL (3) + Transformer (1) = 9 model karsilastirmasi
- Lead-time per-model analizi

### 6.2 Tez Dokumantasyonu
- Model Comparison bolumu
- 9-modelli karsilastirmali performans analizi

### 6.3 Grafik/Diagram
- 9 model icin ROC overlay
- 9 model icin PR overlay
- Lead-time per-aile bar chart
- Transformer attention heatmap (multi-head ortalanmis)

### 6.4 Backend Entegrasyon
- `_WINDOW_MODELS["transformer"]` slot Faz 5'te ayrildi — bu fazda `.pt` dosyasi olusur ve aktive edilir
- `/models/descriptors` artik 9 model donduruyor
- `/predict/window` 4 DL (LSTM, GRU, BiGRU, Transformer) sonucu donduruyor
- `/artifacts/version-comparison` 9-modelli tabloyu serve eder

### 6.5 Faz Ciktisi
- `adim_6_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/{transformer_metrics.json, version_comparison_summary.csv}`, `artifacts/models/transformer.pt`

---

## 7) Aciklanabilirlik (Explainability) + Canli SHAP Top-5

(Detay: [`sepsis-son/phases/faz_07_detay.md`](sepsis-son/phases/faz_07_detay.md))

### 7.1 Implementasyon
- SHAP analizleri (XGB/RF: TreeExplainer, LR: LinearExplainer)
- Attention heatmap (BiGRU AdditiveAttention, Transformer multi-head ortalama)
- LIME local explanation (3 ornek hasta: yuksek/orta/dusuk risk)
- En etkili feature listelerinin cikarilmasi (global ranking)

### 7.2 Tez Dokumantasyonu
- Results — Explainability bolumu
- Klinik yorumlanabilirlik ve guvenilirlik tartismasi

### 7.3 Grafik/Diagram
- 3 SHAP summary plot (XGB, RF, LR)
- 2 attention heatmap (BiGRU, Transformer 24h)
- Global feature ranking bar chart
- 3 LIME local explanation (HTML embed)

### 7.4 Backend Entegrasyon (Yeni)
- **`/predict/snapshot` response genisletilir**: `shap_top5: list[ShapContribution]` alani eklenir (XGBoost SHAP TreeExplainer ile anlik hesap, ~5-20ms)
- `backend/app/services/inference_registry.py::InferenceRegistry._get_shap_explainer` lazy initializer
- **Yeni endpoint**: `GET /artifacts/shap-summary/{model_id}` — onceden hesaplanmis global SHAP ranking
- **Yeni endpoint**: `GET /artifacts/attention/{model_id}` — BiGRU/Transformer 24-saat heatmap matrisi
- Frontend: `/simulator`'da slider hareketinde Top 5 Etken canli guncellenir

### 7.5 Faz Ciktisi
- `adim_7_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/{shap_summary_xgb.json, shap_summary_rf.json, shap_summary_lr.json, attention_summary.json, lime_explanations.json}`, `artifacts/results/explainability/explainability_summary_h6.json`

---

## 8) Kod Finalizasyonu + Tez Derleme

(Detay: [`sepsis-son/phases/faz_08_detay.md`](sepsis-son/phases/faz_08_detay.md))

### 8.1 Implementasyon
- Kod temizligi (ruff, black) ve standardizasyon
- Model kayitlarinin ve sonuc dosyalarinin duzenlenmesi
- Requirements versiyon kilidi (`pip freeze > requirements_locked.txt`)
- E2E smoke test (12 endpoint sirayla)

### 8.2 Tez Dokumantasyonu
- Tum tezin tek dokumana birlestirilmesi (`THESIS_DOCUMENT.md`)
- Sekil ve tablo bicimlerinin son duzeltmeleri
- Faz 1-7 sonuclari ile bolumler entegre edilir

### 8.3 Grafik/Diagram
- Tum tez grafiklerinin tek formatta (PNG 300dpi, font Arial 11pt) yeniden uretilmesi
- `docs/thesis/figures/` altina kopyalanir

### 8.4 Backend Entegrasyon
- `backend/app/main.py` Swagger ornek payload'larinin guncellenmesi (`json_schema_extra`)
- `inference_registry.load_all` smoke test
- E2E test scripti (`verify_pipeline_e2e.py`) tum endpoint'leri tarar

### 8.5 Faz Ciktisi
- `adim_8_YYYY-MM-DD/` altinda `kod/`, `rapor.md`, `grafik_diagramlar/`, `ciktilar/{e2e_test_report.json, requirements_locked.txt}`

---

## 9) Teslim ve Sunum Hazirligi

(Detay: [`sepsis-son/phases/faz_09_detay.md`](sepsis-son/phases/faz_09_detay.md))

### 9.1 Implementasyon
- Sunum dosyasi (PPTX veya Reveal.js, 15-20 slayt)
- Executive summary (1 sayfa)
- 3-dakikalik canli demo senaryosu (Sidebar → Simulator → Aciklanabilirlik)
- Turnitin on kontrolu

### 9.2 Tez Dokumantasyonu
- Referans duzeni, ekler ve son format kontrolu
- Bolum 9 (Sonuc) finalize

### 9.3 Grafik/Diagram
- Sunum icin sadelestirilmis ana grafik seti (8 PNG)
- Tez-savunma akis diyagrami

### 9.4 Backend Entegrasyon
- `backend_smoke_checklist.md` (env: `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`)
- `inference_registry.load_all` smoke test
- Frontend yukleme + slider canli SHAP testi

### 9.5 Faz Ciktisi
- `adim_9_YYYY-MM-DD/` altinda `rapor.md`, `grafik_diagramlar/`, `ciktilar/{sunum.pptx (veya .html), executive_summary.md, backend_smoke_checklist.md}`

---

## Uygulama Kurallari (Zorunlu)

- Her implementasyon adiminin hemen sonrasinda rapor/analiz adimi yazilir.
- Her rapor/analiz adiminin hemen sonrasinda grafik/diagram adimi yazilir.
- Tum fazlarda iki paralel cikti uretilir:
  - Analiz/tez calismasi icin kod ve bulgular
  - Frontend tarafindan kullanilacak backend entegrasyonu (Faz 4, 5, 6, 7, 8)
- Tum ciktilar tarihli klasor duzeni ile arsivlenir.
- En azindan `adim_1_YYYY-MM-DD` klasorunde:
  - `kod/`
  - `rapor.md`
  - `grafik_diagramlar/`
  zorunlu olarak bulunur.
- Faz baslamadan once ilgili `sepsis-son/phases/faz_XX_detay.md` dosyasi okunmalidir.
- Mevcut kod (`src/`, `experiments/`, `scripts/`) **degistirilmez**, yalniz wrapper'larla cagirilir. Backend kod degisiklikleri (`backend/app/services/inference_registry.py`, `backend/app/main.py`, `backend/app/schemas.py`) sadece Faz 5 ve Faz 7'de planli olarak yapilir.
