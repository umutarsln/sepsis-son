# Faz 5 — DL (LSTM/GRU/BiGRU) + Live Window Inference

## 1. Amac

3 DL mimarisini (LSTM, GRU, BiGRU+Attention) PhysioNet 2019 windowed verisinde egitmek; en iyi modelleri "vitrin" durumundan **live inference** moduna gecirerek frontend simulator'da snapshot girdisinden 24-saatlik sentetik pencere uretip canli risk + attention heatmap gostermek.

## 2. Girdi & Cikti

**Girdi:**
- Faz 3 ciktilari: `windows.npz` (X: `(N, 24, 18)`, y: `(N,)`)
- Faz 4'tan veri standartlari (feature sirasi)

**Cikti** (`sepsis-son/adim_5_YYYY-MM-DD/`):
- `kod/`:
  - `train_dl_models.py` (LSTM, GRU, BiGRU+Attention)
  - `extract_attention.py` (BiGRU attention weights)
- `rapor.md` (6 bolum + DL karsilastirma + attention yorum)
- `grafik_diagramlar/`:
  - `train_curves_lstm.png` (loss + AUROC)
  - `train_curves_gru.png`
  - `train_curves_bigru.png`
  - `attention_heatmap_bigru.png` (1 hasta, 24×18 matris)
  - `confusion_matrix_lstm.png`
  - `confusion_matrix_gru.png`
  - `confusion_matrix_bigru.png`
  - `dl_metric_comparison.png`
- `ciktilar/`:
  - `metrics_dl.json`
  - `attention_weights_bigru.npz` (sample patient)
  - `artifacts/models/lstm.pt`, `gru.pt`, `bigru_attn.pt`

## 3. Teknik Adimlar

### 3.A. Egitim
1. **Windowed veri yukle**
   ```python
   from experiments.pytorch.train_rnn_v2 import prepare_tensors
   loaders = prepare_tensors(splits, window=24, batch_size=64)
   ```
2. **3 model egit**
   ```python
   from src.models.rnn import build_model
   for arch in ["lstm", "gru", "bigru_attn"]:
       model = build_model(
           arch=arch, input_dim=18, hidden_dim=64, dropout=0.3, bidirectional=(arch == "bigru_attn"),
       )
       train(model, loaders, epochs=30, lr=1e-3, patience=5, class_weight=True)
       torch.save(model.state_dict(), f"artifacts/models/{arch}.pt")
   ```
3. **Attention weights kaydet (BiGRU)**
   ```python
   from experiments.pytorch.train_rnn_v2 import _collect_attention
   attn = _collect_attention(model, loader_test)  # (N, 24)
   np.savez("ciktilar/attention_weights_bigru.npz", attn=attn)
   ```

### 3.B. Backend Live Inference
4. **`backend/app/services/inference_registry.py` icine `_WINDOW_MODELS` lazy registry ekle**
   ```python
   _WINDOW_MODELS = {
       "lstm": {"path": "artifacts/models/lstm.pt", "arch": "lstm"},
       "gru": {"path": "artifacts/models/gru.pt", "arch": "gru"},
       "bigru_attn": {"path": "artifacts/models/bigru_attn.pt", "arch": "bigru_attn"},
       "transformer": {"path": "artifacts/models/transformer.pt", "arch": "transformer"},  # Faz 6
   }
   ```
5. **`predict_window` metodu** — snapshot'i 24 kere tile + DL inference
   ```python
   def predict_window(self, snapshot: dict, repeat_hours: int = 24) -> dict:
       x = self._snapshot_to_window(snapshot, repeat_hours)  # (1, 24, 18)
       results = []
       for model_id, cfg in _WINDOW_MODELS.items():
           model = self._lazy_load_dl(model_id)
           prob, attn = model(torch.tensor(x))
           results.append({
               "model_id": model_id,
               "risk_score": float(prob),
               "attention_weights": attn.tolist() if attn is not None else None,
           })
       return {"models": results}
   ```
6. **`backend/app/main.py` icine `POST /predict/window`**
   ```python
   @app.post("/predict/window", response_model=WindowPredictionResponse)
   def predict_window(req: WindowPredictionRequest):
       return inference_registry.predict_window(req.snapshot.dict(), req.repeat_hours)
   ```
7. **`backend/app/schemas.py` icine yeni schema**
   ```python
   class WindowPredictionRequest(BaseModel):
       snapshot: PatientSnapshot
       repeat_hours: int = 24
   class WindowModelResult(BaseModel):
       model_id: str
       model_name: str
       risk_score: float
       alert: bool
       attention_weights: list[float] | None  # 24 timestep agirligi
   class WindowPredictionResponse(BaseModel):
       models: list[WindowModelResult]
       window_shape: tuple[int, int]  # (24, 18)
   ```

### 3.C. Frontend
8. **`frontend/src/lib/api.ts` icine `simulatorAPI.predictWindow(snapshot)`**
9. **`frontend/src/app/simulator/page.tsx` altina yeni "Pencere Tabanli (DL)" bolumu**
   - 3 DL modeli kartlari (LSTM, GRU, BiGRU+Attention)
   - BiGRU icin 24-saat attention heatmap gosterimi (Recharts veya custom svg)

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| [`src/models/rnn.py`](../../src/models/rnn.py) | `BiRNNAttention`, `AdditiveAttention`, `build_model` | DL mimari |
| [`experiments/pytorch/train_rnn_v2.py`](../../experiments/pytorch/train_rnn_v2.py) | `prepare_tensors`, `_train_one`, `_predict_proba`, `_collect_attention` | egitim |
| [`experiments/pytorch/train_dl_inclusive.py`](../../experiments/pytorch/train_dl_inclusive.py) | `_prepare`, `_train`, `_predict` | (referans) DL pipeline |
| [`backend/app/services/inference_registry.py`](../backend/app/services/inference_registry.py) | `InferenceRegistry` | mevcut registry — yeni `_WINDOW_MODELS` eklenecek |
| [`backend/app/main.py`](../backend/app/main.py) | `app`, `/predict/snapshot` | yeni `/predict/window` benzeri yapida |
| [`backend/app/schemas.py`](../backend/app/schemas.py) | `PatientSnapshot`, `SnapshotPredictionResponse` | mevcut schema → yeni window schema |

## 5. Yeni Eklenecek Kod

### Egitim wrapper'lari

`sepsis-son/adim_5_*/kod/train_dl_models.py`:
```python
"""3 DL modelini egit, .pt olarak kaydet."""
def main(windows_npz: str, output_dir: str, epochs: int = 30) -> dict[str, dict]: ...
```

`sepsis-son/adim_5_*/kod/extract_attention.py`:
```python
"""BiGRU+Attention modelinden test set attention agirliklarini cikart."""
def main(model_path: str, windows_npz: str, output_npz: str) -> None: ...
```

### Backend (kalici degisiklik — production code)

[`backend/app/services/inference_registry.py`](../backend/app/services/inference_registry.py) icine eklenecek:
- `_WINDOW_MODELS: dict[str, WindowModelConfig]` lazy registry
- `ModelRegistry._lazy_load_dl(self, model_id: str) -> nn.Module`
- `ModelRegistry._snapshot_to_window(self, snapshot: dict, repeat_hours: int) -> np.ndarray` — `(1, 24, 18)`
- `ModelRegistry.predict_window(self, snapshot: dict, repeat_hours: int = 24) -> dict`

[`backend/app/schemas.py`](../backend/app/schemas.py) icine:
- `WindowPredictionRequest`, `WindowModelResult`, `WindowPredictionResponse`

[`backend/app/main.py`](../backend/app/main.py) icine:
- `POST /predict/window` route handler

[`frontend/src/lib/api.ts`](../../frontend/src/lib/api.ts) icine:
- `simulatorAPI.predictWindow(snapshot, repeat_hours=24)`

[`frontend/src/app/simulator/page.tsx`](../../frontend/src/app/simulator/page.tsx) icine:
- "Pencere Tabanli (DL)" bolumu — 3 model karti + attention heatmap bileseni

## 6. Backend Entegrasyonu

| Method | Path | Request | Response | Lazy yukleme |
|---|---|---|---|---|
| POST | `/predict/window` | `WindowPredictionRequest` | `WindowPredictionResponse` | evet |

**Frontend etkisi:**
- `/simulator` sayfasi: snapshot 5-model sonucunun altina **"Pencere Tabanli (DL)"** bolumu eklenir
- 3 DL modeli (LSTM, GRU, BiGRU) yan yana risk skoru kartlari
- BiGRU karti altinda 24-saatlik attention heatmap (saatlik sutun, renk yogunlugu)

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `train_curves_lstm.png` | PNG 300dpi | matplotlib (loss + AUROC vs epoch) | Bolum 6 (DL) — Egitim Egrileri |
| `train_curves_gru.png` | PNG 300dpi | matplotlib | Bolum 6 |
| `train_curves_bigru.png` | PNG 300dpi | matplotlib | Bolum 6 |
| `attention_heatmap_bigru.png` | PNG 300dpi | seaborn `heatmap` (24×18) | Bolum 6 — Attention |
| `confusion_matrix_*.png` × 3 | PNG 300dpi | sklearn `ConfusionMatrixDisplay` | Bolum 6 — CM |
| `dl_metric_comparison.png` | PNG 300dpi | matplotlib `bar` | Bolum 6 — Karsilastirma |

## 8. rapor.md Iskeleti

```markdown
# Adim 5 Raporu — DL (LSTM/GRU/BiGRU) + Live Window Inference

## Amac
3 DL mimarisinin sepsis tahmin performansini olcmek + frontend live demo backend'i.

## Yontem
- Mimariler: LSTM, GRU, BiGRU+Attention
- Window: W=24, hidden=64, dropout=0.3, lr=1e-3, class_weight, early stopping (patience=5)
- Optimizer: Adam, Loss: BCEWithLogits
- Backend: /predict/window — snapshot → 24h sentetik tile → DL inference

## Bulgular
| Model | AUROC | AUPRC | Sens@Spec=0.85 |
|---|---|---|---|
| LSTM | ... | ... | ... |
| GRU | ... | ... | ... |
| BiGRU+Attention | ... | ... | ... |

Attention bulgusu: BiGRU son 6-8 saate yogun agirlik veriyor.

## Sorunlar / Cozumler
- Overfitting (epoch ~10): early stopping + dropout 0.3
- Attention NaN'lari: AdditiveAttention masking dogrulandi
- macOS libomp segfault: lazy load + KMP_DUPLICATE_LIB_OK=TRUE

## Kararlar
- Production model: BiGRU+Attention (en yuksek AUROC + interpretability)
- /predict/window 3 modeli sergiler
- Snapshot → 24h sentetik tile (basit demo); gercek trajectory gelecek faz

## Tezde Karsiligi
- Bolum 6 (Derin Ogrenme Modelleri)
- Bolum 6.4 (Attention Yorumu)
```

## 9. Dogrulama Kriteri

- [ ] 3 `.pt` dosyasi `artifacts/models/` altinda
- [ ] `metrics_dl.json` 3 model icin tum metrikleri iceriyor
- [ ] `attention_weights_bigru.npz` cikti uretildi
- [ ] `grafik_diagramlar/` altinda 8 PNG var
- [ ] `POST /predict/window` curl ile test edildi, 3 model sonucu donuyor
- [ ] BiGRU response'unda `attention_weights` (24-uzunluk array) var
- [ ] Frontend `/simulator` sayfasi "Pencere Tabanli (DL)" bolumu gosteriyor
- [ ] BiGRU karti altinda attention heatmap render ediliyor
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 5 durumu DONE
