# Faz A2 — Paralel Deney: ML Kalibrasyon (Platt / Isotonic)

**Baglantili ana faz:** Faz 4 (Baseline ML)

## 1. Amac

Faz 4'te egitilmis 5 ML modelinin tahmin olasiliklarini kalibre etmek; ozellikle XGBoost'un yuksek Brier (~0.146) ve zayif kalibrasyon egrisini iyilestirmeyi denemek. Val seti uzerinde kalibrasyon fit, test setinde Brier ve ECE ile olcum.

## 2. Girdi & Cikti

**Girdi:**
- `artifacts/models/snapshot_*.pkl` (5 model — Faz 4)
- `processed_setAB.csv` + `splits.json`
- `snapshot_thresholds.json` (referans esikler — karsilastirma icin)

**Cikti** (`sepsis-son/adim_A2_YYYY-MM-DD/`):
- `kod/`:
  - `calibrate_ml_models.py` — her model icin uygun `method`
  - `evaluate_calibration.py` — Brier, ECE, reliability curve verisi
- `rapor.md`
- `grafik_diagramlar/`:
  - `calibration_before_after.png`
  - `brier_ece_comparison.png`
  - `reliability_diagram_all_models.png`
- `ciktilar/`:
  - `calibrated_models_manifest.json` (hangi model hangi method)
  - `metrics_calibration.json` (once/sonra Brier, ECE)
  - `snapshot_calibrated_*.pkl` (veya tek zip/manifest + dosya listesi)

## 3. Teknik Adimlar

1. **Train/val/test satir maskesi** — Faz 3 hasta listesi ile ayni.
2. **Ham olasiliklar** — Her model `predict_proba`[:,1] val ve test'te saklanir (kalibrasyon fit **yalniz val**).
3. **Kalibrasyon sarici:**
   - `sklearn.calibration.CalibratedClassifierCV`
   - RF, XGB (sklearn wrapper veya `cv='prefit'` + base estimator clone politikasi): **`method='isotonic'`** (val yeterli buyuklukte degilse `sigmoid` fallback — raporda acikla).
   - GradientBoosting: `isotonic`
   - LogisticRegression: `sigmoid` (Platt) veya sadece before/after kontrol
   - GaussianNB: `isotonic`
4. **Metrikler** — `sklearn.metrics.brier_score_loss`; ECE: 10-bin expected calibration error (manuel veya `sklearn.calibration.calibration_curve` ile).
5. **Esik etkisi** — Sens@Spec=0.85 kalibre olasilik uzerinden yeniden hesaplanabilir (opsiyonel ikinci tablo).
6. **Backend karar** — XGB icin Brier **>%10 iyilesme** veya **ECE < 0.05** ise kosullu API alani.

## 4. Kullanilacak Mevcut Kod

| Kaynak | Karar | Kullanim |
|---|---|---|
| Faz 4 `.pkl` dosyalari | dogrudan yukle | Base estimator |
| `adim_4_*/kod/train_5_models.py` | referans | Ozellik sutun sirasi ve pozitif agirliklari |

## 5. Yeni Eklenecek Kod

`calibrate_ml_models.py`:
```python
def main(models_dir: str, processed_csv: str, splits_json: str, output_dir: str) -> dict:
    """Her model icin CalibratedClassifierCV; val ile fit, test ile degerlendirme."""
```

`evaluate_calibration.py`:
```python
def compute_ece(y_true, prob, n_bins: int = 10) -> float:
    """Beklenen kalibrasyon hatasi (ECE)."""
```

## 6. Backend Entegrasyonu

**Kosullu** (XGB Brier iyilesmesi > %10 veya ECE < 0.05):

| Degisiklik | Aciklama |
|---|---|
| `snapshot_xgboost_calibrated.pkl` | Opsiyonel ikinci dosya veya ana dosyanin yerine (karar raporda) |
| `schemas.py` — `SnapshotPredictionResponse` | `calibrated_probability: float \| None` |
| `POST /predict/snapshot/explain` | Ayni alan veya aciklama metni |
| `inference_registry.py` | XGB icin kalibre wrapper lazy yukleme |

**Frontend (kosullu):** Simulator'da "Kalibre edilmis risk" ile ham risk yan yana veya tooltip.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `calibration_before_after.png` | PNG 300dpi | calibration_curve × model | Kalibrasyon |
| `brier_ece_comparison.png` | PNG 300dpi | grouped bar before/after | Metrik |
| `reliability_diagram_all_models.png` | PNG 300dpi | multi-line veya facet | Guvenilirlik |

## 8. rapor.md Iskeleti

```markdown
# Adim A2 Raporu — ML Kalibrasyon

## Amac
Olasilik kalitesini iyilestirmek (Brier/ECE).

## Yontem
CalibratedClassifierCV; val fit; test degerlendirme.

## Bulgular
| Model | Brier (once) | Brier (sonra) | ECE (sonra) |

## Sorunlar / Cozumler
Val buyuklugu / isotonic overfit riski.

## Kararlar
Backend calibrated_probability: evet/hayir.

## Tezde Karsiligi
Sonuclar — kalibrasyon alt basligi.
```

## 9. Dogrulama Kriteri

- [ ] 5 model icin before/after Brier tablosu
- [ ] ECE hesaplandi (acik formül veya kod referansi raporda)
- [ ] En az 3 PNG
- [ ] XGB iyilesme esigi ve karar dokumante
- [ ] `IMPLEMENTATION_TRACKER.md` A2 guncellendi
