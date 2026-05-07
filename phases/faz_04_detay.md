# Faz 4 — Baseline ML (5 model) + Snapshot Backend

## 1. Amac

5 klasik ML modelinin (LR, RF, XGBoost, GradientBoosting, GaussianNB) PhysioNet 2019 verisinde sepsis tahmin performansini olcmek; XGBoost icin minimal grid (3×2=6 kombinasyon) hiperparametre arastirmasi yapmak; en iyi modelleri `/predict/snapshot` backend endpoint'ine baglamak (zaten mevcut yapi uzerinde guncelleme).

## 2. Girdi & Cikti

**Girdi:**
- Faz 3 ciktilari: `processed_training_A.csv`, `feature_stats.json`, `splits.json`
- 18 feature: HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2, BaseExcess, FiO2, pH, PaCO2, BUN, Creatinine, Glucose, Lactate, WBC, Platelets

**Cikti** (`sepsis-son/adim_4_YYYY-MM-DD/`):
- `kod/`:
  - `train_5_models.py` (LR, RF, XGB, GB, NB egitimi)
  - `xgb_minimal_grid.py` (XGBoost 3×2 grid)
  - `evaluate_lead_time.py` (lead-time analizi)
- `rapor.md` (6 bolum + 5-model karsilastirma tablosu)
- `grafik_diagramlar/`:
  - `roc_5_models.png` (5 egri overlay + CV mean ± std)
  - `pr_5_models.png`
  - `metric_bar_5_models.png` (AUROC, Sens@Spec=0.85, F1)
  - `lead_time_5_models.png`
  - `xgb_grid_heatmap.png` (max_depth × lr)
- `ciktilar/`:
  - `metrics_5_models.json`
  - `xgb_best_params.json`
  - `lead_time_summary.csv`
  - `artifacts/models/snapshot_<model>.pkl` x 5 (zaten dizin var)

## 3. Teknik Adimlar

1. **Feature/label hazirligi**
   ```python
   from experiments.notebook_aligned.train_notebook_approach_horizon import build_xy
   X_train, y_train, X_val, y_val, X_test, y_test = build_xy(splits)
   ```
2. **5 model egitimi (default hyperparametre)**
   ```python
   from src.models.baseline import LogisticRegressionModel, RandomForestModel, XGBoostModel
   from src.models.additional_models import NaiveBayesModel, GradientBoostingModel
   models = {
       "logistic_regression": LogisticRegressionModel(),
       "random_forest": RandomForestModel(n_estimators=300),
       "xgboost": XGBoostModel(),  # Faz 4.3'te grid'in en iyisiyle override
       "gradient_boosting": GradientBoostingModel(),
       "gaussian_nb": NaiveBayesModel(),
   }
   for name, m in models.items():
       m.fit(X_train, y_train)
   ```
3. **XGBoost minimal grid** (3×2=6 kombinasyon, sadece XGBoost icin)
   ```python
   from itertools import product
   grid = {
       "max_depth": [4, 6, 8],
       "learning_rate": [0.05, 0.1],
   }
   # Manuel: 6 kombinasyon, val AUROC en iyisini sec
   ```
4. **Patient-stratified 5-fold CV** — `experiments.common.patient_based_split` ile her fold patient bazli
5. **Metrikler** — AUROC, AUPRC, Sensitivity@Spec=0.85, F1, Precision, Recall
   ```python
   from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, f1_score
   ```
6. **Lead-time analizi**
   ```python
   from experiments.pytorch.lead_time_analysis import compute_lead_times, threshold_at_specificity
   thr = threshold_at_specificity(y_val, p_val, target_specificity=0.85)
   lead_times = compute_lead_times(y_test, p_test, thr, df_test)
   ```
7. **Snapshot LR + NB icin mevcut script**
   ```bash
   python scripts/train_snapshot_classics.py
   ```
8. **Modelleri artifacts altina kaydet** — `_SNAPSHOT_MODELS` zaten bu pathleri biliyor:
   - `artifacts/models/snapshot_logistic_regression.pkl`
   - `artifacts/models/snapshot_random_forest.pkl`
   - `artifacts/models/snapshot_xgboost.pkl`
   - `artifacts/models/snapshot_gradient_boosting.pkl`
   - `artifacts/models/snapshot_gaussian_nb.pkl`
9. **Snapshot threshold guncellemesi**
   ```bash
   python scripts/build_snapshot_thresholds.py
   ```
10. **Hazir model tekrar kullanim karari (opsiyonel ama oncelikli)**:
    - Daha once egitilmis `.pkl` dosyalari varsa once su kontroller yapilir:
      1. PhysioNet 2019 kaynagi,
      2. 18-feature uyumu,
      3. preprocess uyumu (log1p + scaler stratejisi),
      4. split/provenance bilgisi.
    - PASS ise modeli `sepsis-son` dizinine alip kullan; FAIL ise yeniden egit.

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| [`src/models/baseline.py`](../../src/models/baseline.py) | `LogisticRegressionModel`, `RandomForestModel`, `XGBoostModel` | model siniflari |
| [`src/models/additional_models.py`](../../src/models/additional_models.py) | `NaiveBayesModel`, `GradientBoostingModel` | model siniflari |
| [`experiments/notebook_aligned/train_notebook_approach_horizon.py`](../../experiments/notebook_aligned/train_notebook_approach_horizon.py) | `train_and_evaluate_model`, `build_xy` | egitim + degerlendirme |
| [`experiments/pytorch/versioned_training.py`](../../experiments/pytorch/versioned_training.py) | `_grid_search_model`, `_expand_grid` | (referans) GridSearch yapisi |
| [`experiments/pytorch/lead_time_analysis.py`](../../experiments/pytorch/lead_time_analysis.py) | `compute_lead_times`, `threshold_at_specificity` | lead-time hesaplama |
| [`scripts/train_snapshot_classics.py`](../../scripts/train_snapshot_classics.py) | `main` | LR + NB snapshot egitimi |
| [`scripts/build_snapshot_thresholds.py`](../../scripts/build_snapshot_thresholds.py) | `main`, `_select_threshold_at_specificity` | threshold guncelleme |
| [`api/inference.py`](../../api/inference.py) | `_SNAPSHOT_MODELS`, `_positive_sepsis_proba` | mevcut model registry |
| [`api/preprocessing.py`](../../api/preprocessing.py) | `SnapshotPreprocessor` | snapshot input transform |

## 5. Yeni Eklenecek Kod

`sepsis-son/adim_4_*/kod/train_5_models.py`:
```python
"""5 ML modelini egitir, val/test metriklerini kaydeder."""
def main(processed_csv: str, splits_json: str, output_dir: str) -> dict[str, dict]:
    """Returns: {model_id: {auroc, auprc, sens_at_spec85, f1, lead_time}}"""
```

`sepsis-son/adim_4_*/kod/xgb_minimal_grid.py`:
```python
"""XGBoost icin 3x2=6 kombinasyon arar, en iyiyi kaydeder."""
def grid_search(X_train, y_train, X_val, y_val) -> tuple[dict, float]:
    """Returns: (best_params, best_val_auroc)"""
```

`sepsis-son/adim_4_*/kod/evaluate_lead_time.py`:
```python
"""5 model icin lead-time hesapla ve csv'ye yaz."""
def main(metrics_json: str, splits_json: str, output_csv: str) -> None: ...
```

## 6. Backend Entegrasyonu

**Mevcut endpoint**: `POST /predict/snapshot` (zaten 5 modeli cagiriyor — degisiklik gerekmez).

| Method | Path | Request | Response | Lazy yukleme |
|---|---|---|---|---|
| POST | `/predict/snapshot` | `SnapshotPredictionRequest` | `SnapshotPredictionResponse` | evet |
| GET | `/models/descriptors` | — | `list[ModelDescriptor]` | evet |
| GET | `/preprocessing/feature-stats` | — | `dict[str, FeatureStats]` | yok |

**Yapilacak**:
- 5 yeni `.pkl` dosyasi `artifacts/models/snapshot_*.pkl` olarak yazilir (mevcut kodun beklediği yer)
- `api/inference.py::_SNAPSHOT_MODELS` listesi degismez (zaten 5 model)
- Yeni threshold'lar `artifacts/models/snapshot_thresholds.json` icine yazilir → `api/inference.py` startup'ta okur

**Frontend etkisi**: `/simulator` sayfasinda 5 model kartinin risk skoru otomatik guncellenir; ek frontend degisikligi gerekmez.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `roc_5_models.png` | PNG 300dpi | matplotlib `roc_curve` × 5 + CV std band | Bolum 5 (ML) — ROC |
| `pr_5_models.png` | PNG 300dpi | matplotlib `precision_recall_curve` × 5 | Bolum 5 — PR |
| `metric_bar_5_models.png` | PNG 300dpi | matplotlib `bar` (3 metrik × 5 model) | Bolum 5 — Metrik Ozeti |
| `lead_time_5_models.png` | PNG 300dpi | matplotlib `bar` | Bolum 5 — Lead-time |
| `xgb_grid_heatmap.png` | PNG 300dpi | seaborn `heatmap` (max_depth × lr) | Bolum 5 — XGB Grid |

## 8. rapor.md Iskeleti

```markdown
# Adim 4 Raporu — Baseline ML (5 Model)

## Amac
5 klasik ML modelinin sepsis tahmin performansini olcmek ve `/predict/snapshot`'a baglamak.

## Yontem
- 5 model: LR, RF, XGB, GB, NB
- XGBoost icin minimal grid: max_depth ∈ {4,6,8}, lr ∈ {0.05, 0.1}
- 5-fold patient-stratified CV
- Metrikler: AUROC, AUPRC, Sens@Spec=0.85, F1, Lead-time

## Bulgular
| Model | AUROC | Sens@Spec=0.85 | Lead-time (h) |
|---|---|---|---|
| Logistic Regression | ... | ... | ... |
| Random Forest | ... | ... | ... |
| XGBoost (grid best) | ... | ... | ... |
| Gradient Boosting | ... | ... | ... |
| Gaussian NB | ... | ... | ... |

XGBoost en iyi grid: max_depth=..., lr=...

## Sorunlar / Cozumler
- Class imbalance: scale_pos_weight=neg/pos (XGB), class_weight='balanced' (LR/RF)
- NB cok dusuk olasilik dondurur: kalibrasyon yok, threshold ozel ayar (build_snapshot_thresholds.py @ Spec=0.85)

## Kararlar
- En iyi model: XGBoost (AUROC=...)
- /predict/snapshot tum 5 modeli sergiler (frontend karsilastirma)
- Threshold @ Spec=0.85 her model icin ayri (snapshot_thresholds.json)

## Tezde Karsiligi
- Bolum 5 (Makine Ogrenmesi Modelleri)
- Bolum 5.3 (Karsilastirma) — tablo + grafik
```

## 9. Dogrulama Kriteri

- [ ] 5 `.pkl` dosyasi `artifacts/models/` altinda
- [ ] `snapshot_thresholds.json` guncel
- [ ] `metrics_5_models.json` 5 model icin tum metrikleri iceriyor
- [ ] `xgb_best_params.json` icinde `max_depth`, `learning_rate` var
- [ ] `lead_time_summary.csv` 5 satir
- [ ] Hazir `.pkl` kullanildiysa provenance ve uygunluk kontrolu rapora yazildi
- [ ] `grafik_diagramlar/` altinda 5 PNG var
- [ ] `/predict/snapshot` endpoint 5 model sonucu donduruyor (curl ile test)
- [ ] Frontend `/simulator` sayfasinda 5 model kartlari risk skoru gosteriyor
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 4 durumu DONE
