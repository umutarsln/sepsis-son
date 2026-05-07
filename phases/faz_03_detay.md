# Faz 3 — Preprocessing Pipeline

## 1. Amac

PhysioNet 2019 ham PSV verilerini ML/DL modellerinin tukettigi temiz, normallestirilmis, etiketli ve hasta bazli bolunmus formata donusturmek; data leakage'i hasta bazli stratified split ile engellemek.

## 2. Girdi & Cikti

**Girdi:**
- Faz 2'de uretilen `eda_summary.json` (>%80 missing feature listesi)
- `data/raw/training_setA/`, `data/raw/training_setB/`

**Cikti** (`sepsis-son/adim_3_YYYY-MM-DD/`):
- `kod/run_preprocessing.py` (wrapper)
- `rapor.md` (6 bolum + pipeline akisi + leakage onleme aciklamasi)
- `grafik_diagramlar/`:
  - `pipeline_flow.mmd` + `pipeline_flow.png` (8-adim akis semasi)
  - `dist_before_after_HR.png`
  - `dist_before_after_Temp.png`
  - `dist_before_after_Lactate.png`
  - `train_val_test_split.png` (hasta sayisi bar chart)
- `ciktilar/`:
  - `processed_training_A.csv` (veya symlink `data/processed/...`)
  - `feature_stats.json` (mean/std her feature, train fit)
  - `splits.json` (`train_patients`, `val_patients`, `test_patients` listeleri)

## 3. Teknik Adimlar

1. **Tek tabloya birlestir**
   ```python
   from src.data.loaders import load_kaggle_sepsis_psv_files
   df = load_kaggle_sepsis_psv_files("data/raw/training_setA", "data/raw/training_setB")
   ```
2. **Yuksek missing feature'lari dusur** (Faz 2 ciktisindan `>%80 missing` listesi)
   - `experiments.common._HIGH_MISSING_COLUMNS` zaten bu listeyi tutuyor
3. **Forward fill (hasta bazli)** — `groupby('patient_id').ffill()`
4. **log1p donusum** — laktat, kreatinin, WBC (`scripts.build_inference_scaler.LOG_TRANSFORM_COLS`)
5. **StandardScaler fit (yalniz train uzerinde)** — leakage onleme
   - `experiments.common.apply_notebook_preprocessing` zaten train-only fit yapiyor
6. **Horizon=6 etiket olusturma** — sepsis onset 6 saat oncesini pozitif isaretle
   ```python
   from experiments.common import create_horizon_labels
   df = create_horizon_labels(df, horizon=6)
   ```
7. **Hasta bazli stratified split (60/20/20)**
   ```python
   from experiments.common import patient_based_split
   train, val, test = patient_based_split(df, val_size=0.2, test_size=0.2, seed=42)
   ```
8. **Windowing (W=24, stride=6)** — DL modelleri icin
   ```python
   from experiments.common import build_windows_padded
   X_win, y_win, pids = build_windows_padded(df, window=24, stride=6)
   ```
9. **Tum pipeline'i tek wrapper'da calistir**
   ```python
   python -m sepsis-son.adim_3_*.kod.run_preprocessing \
       --output data/processed \
       --horizon 6 --window 24 --stride 6
   ```
10. **Split sabitleme (karsilastirma adaleti)**:
    - Uretilen `splits.json` Faz 4-7 boyunca degistirilmeden tekrar kullanilir.
    - Yeni model denemeleri ayni split ile raporlanir.

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| [`experiments/common.py`](../../experiments/common.py) | `apply_notebook_preprocessing` | imputation + scaling pipeline |
| [`experiments/common.py`](../../experiments/common.py) | `create_horizon_labels` | h=6 etiketleme |
| [`experiments/common.py`](../../experiments/common.py) | `patient_based_split` | hasta bazli stratified split |
| [`experiments/common.py`](../../experiments/common.py) | `build_windows_padded` | W=24 stride=6 windowing |
| [`experiments/common.py`](../../experiments/common.py) | `_NUMERIC_COLUMNS`, `_LOG_COLUMNS`, `_HIGH_MISSING_COLUMNS` | feature listeleri |
| [`src/features/imputation.py`](../../src/features/imputation.py) | `Imputer.impute` | forward fill alternatifi |
| [`src/features/preprocessing.py`](../../src/features/preprocessing.py) | `Preprocessor` | scaling + panel hazirligi |
| [`src/data/process_psv_data.py`](../../src/data/process_psv_data.py) | `clean_and_prepare_data`, `apply_preprocessing` | ham PSV temizleme |
| [`scripts/build_inference_scaler.py`](../../scripts/build_inference_scaler.py) | `FEATURE_ORDER`, `LOG_TRANSFORM_COLS`, `SCALE_COLS` | feature sirasi sabiti |

## 5. Yeni Eklenecek Kod

`sepsis-son/adim_3_*/kod/run_preprocessing.py`:
```python
"""Faz 3 preprocessing wrapper."""
def main(
    set_a_dir: str,
    set_b_dir: str,
    output_dir: str,
    horizon: int = 6,
    window: int = 24,
    stride: int = 6,
    seed: int = 42,
) -> None:
    """Ham PSV'leri yukler, preprocessing pipeline'i calistirir, splits + scaler kaydeder.

    Cikti:
        - <output_dir>/processed_training_A.csv
        - <output_dir>/feature_stats.json
        - <output_dir>/splits.json
        - <output_dir>/windows.npz (DL icin)
    """
```

## 6. Backend Entegrasyonu

**Bu fazda yeni endpoint yok.** Ancak Faz 4'un kullanacagi sekilde:
- `feature_stats.json` → `artifacts/models/feature_stats.json` olarak kopyalanir (mevcut `api/preprocessing.py::SnapshotPreprocessor` bunu okur)
- Mevcut `/preprocessing/feature-stats` endpoint'i otomatik olarak yeni stats'i serve eder

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `pipeline_flow.mmd` + `.png` | mermaid + PNG | el yazimi | Bolum 4 (Yontem) — Pipeline Akis |
| `dist_before_after_HR.png` | PNG 300dpi | matplotlib `hist` | Bolum 4 — Normallestirme Etkisi |
| `dist_before_after_Temp.png` | PNG 300dpi | matplotlib `hist` | Bolum 4 — Normallestirme Etkisi |
| `dist_before_after_Lactate.png` | PNG 300dpi | matplotlib `hist` (log1p) | Bolum 4 — log1p Etkisi |
| `train_val_test_split.png` | PNG 300dpi | matplotlib `bar` | Bolum 4 — Veri Bolme |

## 8. rapor.md Iskeleti

```markdown
# Adim 3 Raporu — Preprocessing Pipeline

## Amac
Ham PSV → ML/DL modellerinin tukettigi formata donusum.

## Yontem
8-adimli pipeline:
1. Birlestirme, 2. Yuksek missing dusurme, 3. Forward fill, 4. log1p,
5. StandardScaler (train fit), 6. Horizon=6 etiket, 7. Hasta bazli split, 8. Windowing

## Bulgular
- Train/Val/Test hasta sayilari: ... / ... / ...
- Sepsis pozitif orani: train=..., val=..., test=...
- Final feature sayisi: 18 (eski 40+ -> 18)
- Window sayisi: ...
- Scaler train-only fit: leakage yok

## Sorunlar / Cozumler
- Class imbalance (sepsis ~%6): scale_pos_weight (Faz 4) + class_weight (Faz 5)
- Forward fill ICU admit oncesi yok: ilk satir median imputation

## Kararlar
- Final 18 feature: HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2, BaseExcess, FiO2, pH, PaCO2, BUN, Creatinine, Glucose, Lactate, WBC, Platelets
- Horizon=6 (sepsis onset oncesi 6h)
- Window W=24, stride=6 (DL)
- Snapshot inference icin ayri scaler (build_inference_scaler.py)

## Tezde Karsiligi
- Bolum 4 (Yontem) — Veri On Isleme
- Bolum 4.2 (Veri Sizintisi Onleme)
```

## 9. Dogrulama Kriteri

- [ ] `kod/run_preprocessing.py` calisir
- [ ] `processed_training_A.csv` olusur, satir sayisi >0
- [ ] `feature_stats.json` icinde her feature icin mean/std var
- [ ] `splits.json` icinde train/val/test patient_id'leri var, kesisim YOK
- [ ] `splits.json` Faz 4-7 icin sabit referans olarak isaretlendi
- [ ] `grafik_diagramlar/` altinda 5 PNG + 1 MMD var
- [ ] `rapor.md` 6 bolum dolu
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 3 durumu DONE
