# Faz 6 — Transformer + ML/DL/Transformer Karsilastirma + Lead-time

## 1. Amac

Temporal Transformer modelini PhysioNet 2019 windowed verisinde egitmek ve **5 ML + 3 DL + 1 Transformer = 9 model** ailesinin AUROC, AUPRC, Sensitivity ve **lead-time** bazinda kapsamli karsilastirmasini yapmak. Frontend'te `model_type` parametresiyle hangi ailenin gosterilecegini secebilmek.

## 2. Girdi & Cikti

**Girdi:**
- Faz 3: `windows.npz` (DL/Transformer icin)
- Faz 4: 5 ML model + metrikler
- Faz 5: 3 DL model + metrikler
- Faz 5'te eklenen `_WINDOW_MODELS` registry (Transformer slot zaten ayrilmis)

**Cikti** (`sepsis-son/adim_6_YYYY-MM-DD/`):
- `kod/`:
  - `train_transformer.py` (wrapper)
  - `compare_all_families.py` (9 model karsilastirma)
- `rapor.md` (6 bolum + 9-modelli karsilastirma tablosu)
- `grafik_diagramlar/`:
  - `roc_overlay_all_families.png` (9 egri)
  - `pr_overlay_all_families.png`
  - `lead_time_per_family.png`
  - `transformer_attention_heatmap.png`
- `ciktilar/`:
  - `version_comparison_summary.csv`
  - `transformer_metrics.json`
  - `artifacts/models/transformer.pt`

## 3. Teknik Adimlar

### 3.A. Transformer Egitimi
1. **Sabit konfig** — `d_model=128, nhead=4, num_layers=2, dropout=0.2, PE=on`
2. **Egitim**
   ```python
   from src.models.transformer import TemporalTransformer, build_model
   from experiments.pytorch.train_transformer import _train_one
   model = build_model(input_dim=18, d_model=128, nhead=4, num_layers=2, dropout=0.2)
   metrics, preds = _train_one(model, loaders, epochs=30, lr=5e-4, patience=5)
   torch.save(model.state_dict(), "artifacts/models/transformer.pt")
   ```
3. **Attention agirliklarini kaydet (multi-head ortalamasi)**

### 3.B. Karsilastirma
4. **9 model metriklerini topla** — JSON birlestirme:
   - 5 ML metrik (`metrics_5_models.json` — Faz 4)
   - 3 DL metrik (`metrics_dl.json` — Faz 5)
   - 1 Transformer metrik (`transformer_metrics.json`)
5. **Lead-time hesapla** — her model icin
   ```python
   from experiments.pytorch.lead_time_analysis import compute_lead_times, threshold_at_specificity
   for model_id in models:
       thr = threshold_at_specificity(y_val, p_val[model_id], 0.85)
       lt = compute_lead_times(y_test, p_test[model_id], thr, df_test)
   ```
6. **Version comparison summary**
   ```python
   from experiments.pytorch.version_comparison import _read_version, main as run_compare
   run_compare(output="ciktilar/version_comparison_summary.csv")
   ```

### 3.C. Backend Entegrasyonu
7. **`api/inference.py::_WINDOW_MODELS["transformer"]`** Faz 5'te zaten ayrilmis slot — Transformer `.pt` yuklenir
8. **`/models/descriptors`** endpoint Transformer descriptor'unu donmeye baslar (mevcut kod tum modelleri tariyor)
9. **`/predict/window`** Transformer dahil 4 DL modeli dondurmeye baslar

### 3.D. Frontend
10. **`/modeller`** sayfasinda 9-modelli karsilastirma tablosu (mevcut sayfa zaten artifact API'sini kullaniyor — `/artifacts/version-comparison` endpoint'i otomatik guncellenir)

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| [`src/models/transformer.py`](../../src/models/transformer.py) | `PositionalEncoding`, `TemporalTransformer`, `build_model`, `count_parameters` | Transformer mimari |
| [`experiments/pytorch/train_transformer.py`](../../experiments/pytorch/train_transformer.py) | `sample_config`, `_train_one`, `_predict`, `_collect_attn` | Transformer egitimi |
| [`experiments/pytorch/lead_time_analysis.py`](../../experiments/pytorch/lead_time_analysis.py) | `compute_lead_times`, `threshold_at_specificity` | lead-time |
| [`experiments/pytorch/version_comparison.py`](../../experiments/pytorch/version_comparison.py) | `_read_version`, `main` | 9-modelli karsilastirma |
| [`api/inference.py`](../../api/inference.py) | `_WINDOW_MODELS` (Faz 5'te eklendi) | Transformer slot kullanimi |
| [`api/main.py`](../../api/main.py) | `/predict/window`, `/models/descriptors`, `/artifacts/version-comparison` | mevcut endpoint'ler |

## 5. Yeni Eklenecek Kod

### Egitim wrapper'lari

`sepsis-son/adim_6_*/kod/train_transformer.py`:
```python
"""Temporal Transformer egitimi."""
def main(windows_npz: str, output_dir: str, epochs: int = 30) -> dict: ...
```

`sepsis-son/adim_6_*/kod/compare_all_families.py`:
```python
"""5 ML + 3 DL + 1 Transformer = 9 model karsilastirma tablosu."""
def main(metrics_paths: dict[str, str], output_csv: str) -> None: ...
```

### Backend (kalici degisiklik — production code)

[`api/inference.py`](../../api/inference.py) icinde Faz 5'teki `_WINDOW_MODELS["transformer"]` slot'una `.pt` yukleme aktive edilir (Faz 5'te slot tanimliydi, ama `.pt` dosyasi yoktu). Bu fazda dosya olusur.

`/models/descriptors` ve `/predict/window` endpoint'leri otomatik olarak Transformer'i dondurmeye baslar.

## 6. Backend Entegrasyonu

| Method | Path | Request | Response | Lazy yukleme |
|---|---|---|---|---|
| GET | `/models/descriptors` | — | `list[ModelDescriptor]` (artik 9 model) | evet |
| POST | `/predict/window` | `WindowPredictionRequest` | `WindowPredictionResponse` (4 DL: LSTM, GRU, BiGRU, Transformer) | evet |
| GET | `/artifacts/version-comparison` | — | `list[VersionComparisonRow]` | yok |

**Frontend etkisi:**
- `/modeller` sayfasi 9-modelli karsilastirma tablosunu otomatik render eder
- `/simulator` Pencere Tabanli (DL) bolumu artik Transformer kartini da gosterir

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `roc_overlay_all_families.png` | PNG 300dpi | matplotlib (9 egri overlay) | Bolum 7 (Karsilastirma) — ROC |
| `pr_overlay_all_families.png` | PNG 300dpi | matplotlib (9 egri) | Bolum 7 — PR |
| `lead_time_per_family.png` | PNG 300dpi | matplotlib `bar` (9 cubuk) | Bolum 7 — Lead-time |
| `transformer_attention_heatmap.png` | PNG 300dpi | seaborn `heatmap` (24×18, ortalanmis multi-head) | Bolum 7 — Transformer Attention |

## 8. rapor.md Iskeleti

```markdown
# Adim 6 Raporu — Transformer + Karsilastirma + Lead-time

## Amac
Temporal Transformer egitimi + 9-modelli kapsamli karsilastirma + lead-time analizi.

## Yontem
- Transformer: d_model=128, nhead=4, num_layers=2, dropout=0.2, PE=on
- Karsilastirma: 5 ML (Faz 4) + 3 DL (Faz 5) + Transformer
- Lead-time: threshold @ Spec=0.85, sepsis onset oncesi ortalama saat

## Bulgular
| Aile | Model | AUROC | AUPRC | Lead-time (h) |
|---|---|---|---|---|
| ML | LR | ... | ... | ... |
| ML | RF | ... | ... | ... |
| ML | XGB | ... | ... | ... |
| ML | GB | ... | ... | ... |
| ML | NB | ... | ... | ... |
| DL | LSTM | ... | ... | ... |
| DL | GRU | ... | ... | ... |
| DL | BiGRU+Att | ... | ... | ... |
| Transformer | TT | ... | ... | ... |

En yuksek AUROC: ...
En uzun lead-time: ...

## Sorunlar / Cozumler
- PE on/off ablasyon: PE=on ile +0.X AUROC
- Transformer egitim yavas (CPU): batch_size=32, num_workers=2

## Kararlar
- Production icin: ... (en iyi)
- Frontend default: en yuksek AUROC modeli
- Backend `/predict/window` 4 DL'i parallel dondurur (lazy load)

## Tezde Karsiligi
- Bolum 7 (Transformer ve Karsilastirma)
- Bolum 7.3 (Aile Karsilastirma Tablosu)
```

## 9. Dogrulama Kriteri

- [ ] `transformer.pt` `artifacts/models/` altinda
- [ ] `transformer_metrics.json` mevcut
- [ ] `version_comparison_summary.csv` 9 satir (5 ML + 3 DL + 1 TT)
- [ ] `grafik_diagramlar/` altinda 4 PNG var
- [ ] `/models/descriptors` 9 model donduruyor
- [ ] `/predict/window` Transformer dahil 4 DL sonucu donduruyor
- [ ] Frontend `/modeller` sayfasi 9-modelli tabloyu render ediyor
- [ ] Frontend `/simulator` Transformer kartini gosteriyor
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 6 durumu DONE
