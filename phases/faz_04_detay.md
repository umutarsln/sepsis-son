# Faz 4 — Baseline ML (5 model) + Snapshot Backend

## 1. Amac

5 klasik ML modelinin (LR, RF, XGBoost, GradientBoosting, GaussianNB) PhysioNet 2019 verisinde sepsis tahmin performansini olcmek; XGBoost icin minimal grid (3×2=6 kombinasyon) hiperparametre arastirmasi yapmak; en iyi modelleri `/predict/snapshot` backend endpoint'ine baglamak (zaten mevcut yapi uzerinde guncelleme).

## 2. Girdi & Cikti

**Girdi:**
- Faz 3 ciktilari: `processed_setAB.csv`, `feature_stats.json`, `splits.json`
- 18 feature (feature_stats.json sirasinda): HR, O2Sat, Temp, MAP, Resp, BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets, Age, HospAdmTime, ICULOS, Gender_0, Gender_1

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

1. **Feature/label hazirligi** — `processed_setAB.csv` + `splits.json` okunur; `feature_stats.json`'daki feature_order ile sutun sirasi sabitlenir
2. **5 model egitimi (default hyperparametre)** — `sepsis-son/adim_4_*/kod/train_5_models.py` icinde dogrudan scikit-learn / xgboost API kullanilir; `sepsis-final/src/` import edilmez (kopya-uyarla politikasi):
   ```python
   # kopyala-uyarla: src/models/baseline.py referans alinarak sifirdan yazilir
   from sklearn.linear_model import LogisticRegression
   from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
   from sklearn.naive_bayes import GaussianNB
   from xgboost import XGBClassifier
   models = {
       "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000),
       "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced"),
       "xgboost": XGBClassifier(scale_pos_weight=neg_pos_ratio, eval_metric="logloss"),
       "gradient_boosting": GradientBoostingClassifier(),
       "gaussian_nb": GaussianNB(),
   }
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

| Modul (kaynak) | Karar | Bu fazdaki kullanim |
|---|---|---|
| `sepsis-final/src/models/baseline.py` | **kopya-uyarla** | `train_5_models.py` icinde scikit-learn API dogrudan kullanilir; wrapper sinif yerine fonksiyon yazilir |
| `sepsis-final/src/models/additional_models.py` | **kopya-uyarla** | NB ve GB icin ayni yaklasim |
| `sepsis-final/experiments/pytorch/lead_time_analysis.py` | **kopya-uyarla** | `compute_lead_times`, `threshold_at_specificity` mantigi adapt edilir |
| `sepsis-son/backend/app/services/inference_registry.py` | **dogrudan guncelle** | 5 yeni `.pkl` path'i `_SNAPSHOT_MODELS`'a eklenir |
| `sepsis-son/backend/app/main.py` | **degismez** | `/predict/snapshot` endpoint zaten mevcut |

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
- 5 yeni `.pkl` dosyasi `artifacts/models/snapshot_*.pkl` olarak yazilir
- `backend/app/services/inference_registry.py::_SNAPSHOT_MODELS` yollari dogrulandi/guncellendi
- Yeni threshold'lar `artifacts/models/snapshot_thresholds.json` icine yazilir → `inference_registry.py` startup'ta okur

**Frontend etkisi**: `/simulator` sayfasinda 5 model kartinin risk skoru otomatik guncellenir; ek frontend degisikligi gerekmez.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `roc_5_models.png` | PNG 300dpi | matplotlib `roc_curve` × 5 + CV std band | Bolum 5 (ML) — ROC |
| `pr_5_models.png` | PNG 300dpi | matplotlib `precision_recall_curve` × 5 | Bolum 5 — PR |
| `metric_bar_5_models.png` | PNG 300dpi | matplotlib `bar` (3 metrik × 5 model) | Bolum 5 — Metrik Ozeti |
| `lead_time_5_models.png` | PNG 300dpi | matplotlib `bar` | Bolum 5 — Lead-time |
| `xgb_grid_heatmap.png` | PNG 300dpi | seaborn `heatmap` (max_depth × lr) | Bolum 5 — XGB Grid |
| `calibration_5_models.png` | PNG 300dpi | sklearn `calibration_curve` × 5 (Brier + ECE not) | Bolum 5 — Kalibrasyon |
| `feature_importance_xgb_rf.png` | PNG 300dpi | matplotlib `barh` (XGB gain + RF impurity, yan yana) | Bolum 5 — Feature Onemi |
| `confusion_matrix_5_models.png` | PNG 300dpi | sklearn `ConfusionMatrixDisplay` × 5 (1×5 subplot, threshold @ Spec=0.85) | Bolum 5 — Confusion Matrix |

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
- [ ] `grafik_diagramlar/` altinda 8 PNG var (roc, pr, metric_bar, lead_time, xgb_grid, calibration, feature_importance, confusion_matrix)
- [ ] `/predict/snapshot` endpoint 5 model sonucu donduruyor (curl ile test)
- [ ] Frontend `/simulator` sayfasinda 5 model kartlari risk skoru gosteriyor
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 4 durumu DONE
