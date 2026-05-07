# Faz 7 — Explainability (SHAP + Attention + LIME) + Canli SHAP Top-5

## 1. Amac

Modelleri klinik olarak yorumlanabilir hale getirmek: 3 ML model (XGB/RF/LR) icin SHAP global onem siralamasi; BiGRU/Transformer icin attention heatmap; 3 ornek hasta icin LIME local explanation. Frontend'te interaktif demo icin **`/predict/snapshot` response'una anlik XGBoost SHAP top-5** eklenir — slider hareket ettiginde top feature'lar canli guncellenir.

## 2. Girdi & Cikti

**Girdi:**
- Faz 4: 5 ML model `.pkl`
- Faz 5: BiGRU+Attention `.pt` + attention weights
- Faz 6: Transformer `.pt`

**Cikti** (`sepsis-son/adim_7_YYYY-MM-DD/`):
- `kod/`:
  - `compute_shap.py` (XGB/RF/LR SHAP)
  - `compute_lime.py` (3 hasta LIME)
  - `extract_attention_heatmaps.py` (BiGRU + Transformer)
- `rapor.md` (6 bolum + klinik yorumlanabilirlik tartismasi)
- `grafik_diagramlar/`:
  - `shap_summary_xgb.png`
  - `shap_summary_rf.png`
  - `shap_summary_lr.png`
  - `attention_heatmap_bigru_24h.png`
  - `attention_heatmap_transformer_24h.png`
  - `feature_ranking_global.png`
  - `lime_local_patient_<id1>.html`
  - `lime_local_patient_<id2>.html`
  - `lime_local_patient_<id3>.html`
- `ciktilar/`:
  - `shap_summary_xgb.json`, `shap_summary_rf.json`, `shap_summary_lr.json`
  - `attention_summary.json` (BiGRU + Transformer ortalama heatmap)
  - `lime_explanations.json`
  - `artifacts/results/explainability/explainability_summary_h6.json` (mevcut formata uyumlu)

## 3. Teknik Adimlar

### 3.A. Onceden Hesaplama (Artifact Uretimi)
1. **SHAP — klasik modeller**
   ```python
   from experiments.pytorch.explainability import shap_for_classical
   shap_for_classical(
       models={"xgb": xgb_model, "rf": rf_model, "lr": lr_model},
       X_test=X_test,
       output_dir="ciktilar/",
   )
   ```
2. **Attention heatmap — BiGRU + Transformer**
   ```python
   from experiments.pytorch.explainability import attention_heatmap
   attention_heatmap(
       model=bigru_model,
       X_test_window=X_win_test,
       output_path="grafik_diagramlar/attention_heatmap_bigru_24h.png",
   )
   ```
3. **LIME — 3 hasta**
   ```python
   from experiments.pytorch.explainability import lime_local_explanations
   sample_patient_ids = ["p_high_risk", "p_medium_risk", "p_low_risk"]
   lime_local_explanations(
       model=xgb_model,
       X_train=X_train,
       feature_names=FEATURE_ORDER,
       patients=[X_test[i] for i in sample_indices],
       output_dir="grafik_diagramlar/",
   )
   ```
4. **Sonuclari `artifacts/results/explainability/explainability_summary_h6.json` formatinda yaz**:
   ```json
   {
     "horizon": 6, "window": 24,
     "classical_rankings": {"xgb": [...], "rf": [...], "lr": [...]},
     "lime": {"patient_<id>": [...]},
     "attention_summary": {"bigru_attn": [...], "transformer": [...]}
   }
   ```

### 3.B. Backend — Anlik SHAP Top-5
5. **`backend/app/services/inference_registry.py` icine `_get_shap_explainer(model_id)` lazy initializer**
   ```python
   _SHAP_EXPLAINERS: dict[str, shap.TreeExplainer] = {}
   def _get_shap_explainer(self, model_id: str = "xgboost") -> shap.TreeExplainer:
       if model_id not in self._SHAP_EXPLAINERS:
           model = self._lazy_load(model_id)
           self._SHAP_EXPLAINERS[model_id] = shap.TreeExplainer(model)
       return self._SHAP_EXPLAINERS[model_id]
   ```
6. **`predict_snapshot` icinde XGBoost SHAP top-5 hesapla**
   ```python
   def predict_snapshot(self, snapshot: dict) -> dict:
       result = {...}  # mevcut logic
       try:
           explainer = self._get_shap_explainer("xgboost")
           shap_values = explainer.shap_values(X)  # (1, 18)
           top5 = np.argsort(np.abs(shap_values[0]))[-5:][::-1]
           result["shap_top5"] = [
               {"feature": FEATURE_ORDER[i], "shap_value": float(shap_values[0][i]), "abs_shap": float(abs(shap_values[0][i]))}
               for i in top5
           ]
       except Exception:
           result["shap_top5"] = None
       return result
   ```
7. **`backend/app/schemas.py::SnapshotPredictionResponse`** icine `shap_top5: list[ShapContribution] | None`
8. **Yeni endpoint'ler**:
   ```python
   @app.get("/artifacts/shap-summary/{model_id}")
   def get_shap_summary(model_id: str): ...

   @app.get("/artifacts/attention/{model_id}")
   def get_attention(model_id: str): ...
   ```

### 3.C. Frontend
9. **`frontend/src/lib/api.ts`** icinde `simulatorAPI.getShapSummary(modelId)`, `getAttention(modelId)`
10. **`frontend/src/app/simulator/page.tsx`** — slider altinda canli "Top 5 Etken" kutusu (response.shap_top5)
11. **`frontend/src/app/aciklanabilirlik/page.tsx`** zaten artifact API kullaniyor — yeni endpoint'lerle otomatik calisacak

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| [`experiments/pytorch/explainability.py`](../../experiments/pytorch/explainability.py) | `shap_for_classical`, `lime_local_explanations`, `attention_heatmap`, `_write_report` | tum onceden-hesaplama |
| [`experiments/interpretability_analysis.py`](../../experiments/interpretability_analysis.py) | `calculate_shap_values`, `calculate_integrated_gradients`, `extract_attention_weights`, `calculate_lime_explanations` | (yedek/referans) |
| [`backend/app/services/inference_registry.py`](../backend/app/services/inference_registry.py) | `InferenceRegistry.predict_snapshot`, `_lazy_load` | SHAP top-5 entegrasyonu |
| [`backend/app/main.py`](../backend/app/main.py) | endpoint route'lari | mevcut endpoint'ler korunur |
| [`backend/app/schemas.py`](../backend/app/schemas.py) | `SnapshotPredictionResponse` | `shap_top5` alani eklenir |
| [`frontend/src/app/aciklanabilirlik/page.tsx`](../../frontend/src/app/aciklanabilirlik/page.tsx) | mevcut sayfa | yeni endpoint'lere otomatik baglanir |

## 5. Yeni Eklenecek Kod

### Hesaplama wrapper'lari

`sepsis-son/adim_7_*/kod/compute_shap.py`:
```python
"""3 klasik model icin SHAP global ranking."""
def main(models_dir: str, X_test_npz: str, output_dir: str) -> None: ...
```

`sepsis-son/adim_7_*/kod/compute_lime.py`:
```python
"""3 sample hasta icin LIME local explanation."""
def main(model_path: str, X_train_npz: str, X_test_npz: str, sample_indices: list[int], output_dir: str) -> None: ...
```

`sepsis-son/adim_7_*/kod/extract_attention_heatmaps.py`:
```python
"""BiGRU + Transformer attention heatmap'leri uretir."""
def main(bigru_path: str, transformer_path: str, X_win_test_npz: str, output_dir: str) -> None: ...
```

### Backend (kalici degisiklik)

[`backend/app/services/inference_registry.py`](../backend/app/services/inference_registry.py):
- `ModelRegistry._SHAP_EXPLAINERS: dict` (instance attribute)
- `ModelRegistry._get_shap_explainer(model_id: str) -> shap.TreeExplainer`
- `ModelRegistry.predict_snapshot` icine SHAP top-5 hesabi (XGBoost)

[`backend/app/schemas.py`](../backend/app/schemas.py):
- `class ShapContribution(BaseModel): feature: str; shap_value: float; abs_shap: float`
- `SnapshotPredictionResponse.shap_top5: list[ShapContribution] | None = None`
- `class AttentionRow(BaseModel): timestep: int; feature: str; weight: float`

[`backend/app/main.py`](../backend/app/main.py):
- `GET /artifacts/shap-summary/{model_id}` — `artifacts/results/explainability/shap_summary_<model>.json` serve
- `GET /artifacts/attention/{model_id}` — `artifacts/results/explainability/attention_summary.json` serve

[`frontend/src/lib/api.ts`](../../frontend/src/lib/api.ts):
- `simulatorAPI.getShapSummary(modelId: string)`
- `artifactsAPI.getAttention(modelId: string)`

[`frontend/src/app/simulator/page.tsx`](../../frontend/src/app/simulator/page.tsx):
- Risk kartlari altinda "Top 5 Etken (Canli)" bolumu — `response.shap_top5` map

## 6. Backend Entegrasyonu

| Method | Path | Request | Response | Lazy yukleme |
|---|---|---|---|---|
| POST | `/predict/snapshot` | `SnapshotPredictionRequest` | `SnapshotPredictionResponse` (artik `shap_top5` icerir) | evet (TreeExplainer) |
| GET | `/artifacts/shap-summary/{model_id}` | — | global ranking JSON | yok (statik dosya) |
| GET | `/artifacts/attention/{model_id}` | — | 24×18 weight matrix | yok |
| GET | `/artifacts/feature-ranking` | — | (mevcut) | yok |
| GET | `/artifacts/lime` | — | (mevcut) | yok |

**Frontend etkisi:**
- `/simulator`: slider hareketinde **Top 5 Etken** canli guncellenir (5-20 ms gecikme)
- `/aciklanabilirlik`: SHAP global bar + attention heatmap (BiGRU/Transformer) + LIME embed

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `shap_summary_xgb.png` | PNG 300dpi | `shap.summary_plot` | Bolum 8 (Aciklanabilirlik) — XGB SHAP |
| `shap_summary_rf.png` | PNG 300dpi | `shap.summary_plot` | Bolum 8 — RF SHAP |
| `shap_summary_lr.png` | PNG 300dpi | `shap.summary_plot` | Bolum 8 — LR SHAP |
| `attention_heatmap_bigru_24h.png` | PNG 300dpi | seaborn `heatmap` | Bolum 8 — BiGRU Attention |
| `attention_heatmap_transformer_24h.png` | PNG 300dpi | seaborn `heatmap` | Bolum 8 — Transformer Attention |
| `feature_ranking_global.png` | PNG 300dpi | matplotlib `barh` | Bolum 8 — Global Ranking |
| `lime_local_patient_<id>.html` × 3 | HTML | LIME `as_html` | Bolum 8 — LIME Ornekleri |

## 8. rapor.md Iskeleti

```markdown
# Adim 7 Raporu — Explainability + Canli SHAP Top-5

## Amac
Klinik olarak yorumlanabilir tahmin: SHAP/Attention/LIME + frontend canli SHAP top-5.

## Yontem
- SHAP TreeExplainer: XGB, RF
- SHAP LinearExplainer: LR
- Attention extraction: BiGRU AdditiveAttention, Transformer multi-head ortalamasi
- LIME: 3 hasta (yuksek/orta/dusuk risk)
- Backend live: TreeExplainer cache + 5-20 ms hesap

## Bulgular
- SHAP top-5 (XGB): Lactate, HR, Temp, WBC, Creatinine
- BiGRU attention: son 6-8 saate yogun
- LIME yuksek-risk hasta: ... feature'lari pozitif katki
- Transformer attention: orta saatlerde (saat 10-15) yogunlasma

## Sorunlar / Cozumler
- TreeExplainer tek seferde fit: lazy + cache (ilk istek ~100ms, sonraki ~5ms)
- LIME yavas: precompute, sample sayisi 100'e dustu
- Attention masking: padding zero, NaN guard

## Kararlar
- /predict/snapshot her cevapta SHAP top-5 (XGBoost ana model)
- LIME ve attention onceden hesaplanmis (her hasta canli LIME yavas)
- Frontend simulator'da slider degisiminde top-5 canli guncellenir

## Tezde Karsiligi
- Bolum 8 (Aciklanabilirlik)
- Bolum 8.4 (Klinik Yorumlanabilirlik)
```

## 9. Dogrulama Kriteri

- [ ] `shap_summary_<model>.json` × 3 olustu
- [ ] `attention_summary.json` BiGRU + Transformer iceriyor
- [ ] `lime_explanations.json` 3 hasta iceriyor
- [ ] `grafik_diagramlar/` altinda 6 PNG + 3 HTML var
- [ ] `POST /predict/snapshot` response'unda `shap_top5` alani var (5 eleman)
- [ ] `GET /artifacts/shap-summary/xgboost` JSON donduruyor
- [ ] `GET /artifacts/attention/bigru_attn` 24×18 matris donduruyor
- [ ] Frontend `/simulator` slider'i hareket ettirildiginde Top 5 Etken kutusu degisiyor
- [ ] Frontend `/aciklanabilirlik` SHAP bar + attention heatmap render ediyor
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 7 durumu DONE
