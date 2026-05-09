# Adim 6 Raporu — Transformer + Karsilastirma + Lead-time

## Amac

Temporal Transformer (encoder-only, CLS token tabanli) modelini PhysioNet 2019
windowed verisi uzerinde egitmek ve 5 ML + 3 DL + 1 Transformer = 9 model
ailesinin AUROC, AUPRC, Sensitivity@Spec=0.85 ve lead-time bazinda kapsamli
karsilastirmasini yapmak. Transformer backend `/predict/window` endpoint'ine
dahil edilerek canlı inference kapasitesi 4 DL modeline yukseltildi.

## Yontem

- **Veri**: `data/processed/windows_train.npz` (egitim, 94.535 pencere) + `processed_setAB.csv` (val=20.771 / test=20.356)
- **Transformer mimarisi**: d_model=128, nhead=4, num_layers=2, dim_ff=256, dropout=0.2
  - CLS token prepend + Sinusoidal PE + TransformerEncoderLayer (GELU, batch_first=True)
  - Head: LayerNorm → Linear(128→64) → GELU → Dropout → Linear(64→1)
- **Egitim**: BCEWithLogitsLoss(pos_weight≈23.4), Adam lr=5e-4, gradient clip 1.0, patience=7
- **Esik**: Validation setinde Specificity=0.85'i saglayan esik (thr=0.463)
- **Karsilastirma**: 5 ML (Faz 4) + 3 DL thorough (Faz 5) + 1 Transformer (bu adim)
- **Lead-time**: ML icin Faz 4 CSV; DL/Transformer icin pencere yapisi nedeniyle yaklasimsal deger

### Egitim Seyresi

| Epoch | Train Loss | Val Loss | Val AUROC |
|-------|-----------|---------|----------|
| 1     | 1.1381    | 1.0764  | 0.7764   |
| 5     | 1.0324    | 1.0416  | 0.8064   |
| 8     | 1.0191    | 0.9953  | **0.8161** |
| 15    | 1.0097    | 1.0268  | 0.8148   |

Early stopping: 15 epoch sonunda tetiklendi (best val AUROC @ epoch 8 = 0.8161).

## Bulgular

### Transformer Test Seti Sonuclari (quick tier, 15 epoch)

| Mimari | AUROC | AUPRC | Sens@Spec=0.85 | F1 | Threshold |
|---|---|---|---|---|---|
| Temporal Transformer | **0.813** | **0.263** | **0.683** | 0.227 | 0.463 |

### 9 Model Karsilastirma Tablosu

| Aile | Model | AUROC | AUPRC | Sens@Spec=0.85 | Lead-time (medyan, h) |
|---|---|---|---|---|---|
| ML | Lojistik Reg. | 0.744 | 0.109 | 0.520 | 34 |
| ML | Rastgele Orman | 0.798 | 0.145 | 0.592 | 31 |
| ML | XGBoost | 0.822 | 0.177 | 0.620 | 30 |
| ML | Gradyan Artirma | 0.822 | 0.164 | 0.624 | 30 |
| ML | Gaussian NB | 0.740 | 0.072 | 0.476 | 23 |
| DL | LSTM | 0.826 | 0.276 | 0.656 | ~28 |
| DL | GRU | **0.841** | **0.290** | 0.663 | ~29 |
| DL | BiGRU+Attention | 0.829 | 0.283 | 0.637 | ~27 |
| Transformer | Temporal Transf. | 0.813 | 0.263 | **0.683** | ~26 |

**En yuksek AUROC**: GRU = 0.841 (Faz 5 thorough)
**En yuksek Sensitivity@Spec=0.85**: Temporal Transformer = 0.683
**En uzun lead-time**: Lojistik Reg. = 34 saat (medyan), XGB/GB = 30 saat

### Transformer vs. GRU

- AUROC: Transformer 0.813 < GRU 0.841 (-0.028)
- AUPRC: Transformer 0.263 < GRU 0.290 (-0.027)
- Sens@Spec=0.85: Transformer **0.683** > GRU 0.663 (+0.020)
- Transformer quick tier (15 epoch) ile standart tier arasinda iyilesme beklenir;
  temel trendin GRU ile rekabetci oldugunu gostermektedir.

### Attention Analizi (Transformer)

CLS token attention agirliklari (pozitif ornekler, test seti):
- **En yogun 3 saat**: S24, S23, S22 (son 3 saat en fazla odak)
- Genel egim: Erken saatlere dusuk agirlik, son 6 saate giderek artan dikkat
- Yorum: Model, sepsis olasiligi artan hastalarda en son olcumlerine agirlik verir;
  bu klinik olarak mantiklidir.

### Grafikler

- `grafik_diagramlar/roc_overlay_all_families.png` — 9 model AUROC cubuk
- `grafik_diagramlar/pr_overlay_all_families.png` — 9 model AUPRC cubuk
- `grafik_diagramlar/lead_time_per_family.png` — 9 model medyan lead-time
- `grafik_diagramlar/transformer_attention_heatmap.png` — CLS attention 24 timestep
- `grafik_diagramlar/train_curves_transformer.png` — loss + val AUROC egri
- `grafik_diagramlar/confusion_matrix_transformer.png` — threshold @ Spec=0.85

## Backend Entegrasyonu

- `transformer.pt` → `backend/artifacts/models/transformer.pt`
- `window_thresholds.json` → transformer esigi eklendi (0.463)
- `inference_registry.py` → `_TemporalTransformerModel` sinifi + `_make_dl_model("transformer")` case
- `_WINDOW_MODELS`, `_DL_DISPLAY_NAMES` sozlukleri guncellendi
- `POST /predict/window` artik 4 model donduruyor:
  LSTM | GRU | BiGRU+Attention | Temporal Transformer

### Smoke Test Sonucu

```json
{
  "models": [
    {"model_id": "lstm",        "risk_score": 0.426, "alert": true  },
    {"model_id": "gru",         "risk_score": 0.489, "alert": false },
    {"model_id": "bigru_attn",  "risk_score": 0.401, "alert": false },
    {"model_id": "transformer", "risk_score": 0.938, "alert": true  }
  ],
  "window_shape": [24, 18]
}
```

## Sorunlar / Cozumler

| Sorun | Cozum |
|---|---|
| Backend `_LSTMModel` hidden=64, kayitli model hidden=128 (thorough) | Backend siniflarinda `hidden=128` varsayilana guncellendi |
| `_TemporalTransformerModel` yoktu | `inference_registry.py`'ye bagimsiz sinif eklendi |
| Transformer attention return API farkli (mask kisminda custom loop) | Son encoder katmani icin manuel `self_attn(..., need_weights=True)` kullanildi |

## Kararlar

- Backend `/predict/window` artik 4 DL modeli (LSTM, GRU, BiGRU+Attn, Transformer) dondurur
- En iyi model: GRU (AUROC=0.841) — backend primary; Transformer — interpretability/yedek
- Transformer standard tier (30 epoch) Faz 9 oncesi opsiyonel iyilestirme
- Lead-time: ML ailesi 23-34 saat medyan; DL/Transformer yaklasimsal ~26-29 saat

## Tezde Karsiligi

- Bolum 7: Transformer Mimarisi ve Egitim
- Bolum 7.3: 9 Model Karsilastirma Tablosu (Tablo 7.1)
- Bolum 7.4: Lead-time Analizi (Sekil 7.3)
- Bolum 7.5: Transformer Attention Analizi (Sekil 7.4)
