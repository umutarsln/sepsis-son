# Adim 5 Raporu — DL (LSTM/GRU/BiGRU+Attention) + Window Inference

## Amac

Bu fazda 3 derin ogrenme modelinin (LSTM, GRU, BiGRU+Attention) PhysioNet 2019
windowed verisi uzerindeki sepsis tahmin performansi olculmus; en iyi modeller
backend `/predict/window` endpointine baglanmistir. Modeller Faz 4 flat ML
sonuclariyla karsilastirilarak zamansal ozutlerin katkilari analiz edilmistir.
Faz 5, uc egitim tier'ina (quick/standard/thorough) bolunmustur.

## Yontem

- **Veri**: `data/processed/windows_train.npz` (X: 94535×24×18) — egitim
  - Val/test: `processed_setAB.csv`'den splits.json hasta-bazli bolme
  - Train: 94 535 | Val: 20 771 | Test: 20 356 pencere
  - y_pos: egitim=%4.09, val=%4.00, test=%4.10
- **Hedef**: HorizonLabel h=6 (Faz 4 ile ayni)
- **Pencere**: W=24, stride=6, pad (Faz 3 ile ayni)
- **Mimariler**:
  - `LSTMModel`: 2 katmanli LSTM, son gizli durum -> head
  - `GRUModel`: 2 katmanli GRU, son gizli durum -> head
  - `BiGRUAttention`: 2 katmanli BiGRU + Bahdanau Attention -> head
- **Kayip**: BCEWithLogitsLoss, pos_weight ≈ neg/pos (~24×)
- **Optimizer**: Adam lr=1e-3, gradient clipping max_norm=1.0
- **Metrikler**: AUROC, AUPRC, Sensitivity@Specificity=0.85, F1
- **Threshold**: Spec=0.85 uzerinden val setinde belirlendi
- **Kod**: `adim_5_2026-05-08/kod/train_dl_models.py`, `extract_attention.py`

### Egitim Tier'lari

| Tier | Epochs | Hidden | Batch | Patience | Durum |
|---|---|---|---|---|---|
| quick | 10 | 64 | 128 | — | DONE |
| standard | 20 | 64 | 128 | 5 | DONE |
| thorough | 30 | 128 | 128 | 7 | DONE |

## Bulgular

### Quick Tier (Test Seti)

| Mimari | AUROC | AUPRC | Sens@Spec=0.85 | F1 | Threshold |
|---|---|---|---|---|---|
| LSTM | **0.831** | 0.287 | 0.635 | 0.261 | 0.483 |
| GRU | **0.831** | 0.276 | **0.657** | 0.268 | 0.541 |
| BiGRU+Attention | 0.821 | 0.282 | 0.653 | 0.266 | 0.523 |

### Standard Tier (Test Seti — 20 epoch, patience=5)

| Mimari | AUROC | AUPRC | Sens@Spec=0.85 | F1 | Threshold |
|---|---|---|---|---|---|
| LSTM | **0.836** | **0.301** | 0.655 | 0.269 | 0.483 |
| GRU | **0.836** | 0.285 | **0.659** | **0.272** | 0.515 |
| BiGRU+Attention | 0.826 | 0.282 | 0.650 | 0.266 | 0.405 |

### Thorough Tier (Test Seti — 30 epoch, hidden=128, patience=7)

| Mimari | AUROC | AUPRC | Sens@Spec=0.85 | F1 | Threshold |
|---|---|---|---|---|---|
| LSTM | 0.826 | 0.276 | 0.656 | 0.264 | 0.372 |
| GRU | **0.841** | 0.290 | **0.663** | **0.271** | 0.611 |
| BiGRU+Attention | 0.829 | 0.283 | 0.637 | 0.265 | 0.481 |

**Not**: LSTM erken durdurma (epoch 18); daha buyuk kapasitede bir miktar sapma/overfit goruldu.
GRU ise standard tier’a gore **+0.005 AUROC** ile en iyi skoru verdi.

### Tum Tier’ların Ozeti (Test AUROC)

| Mimari | quick | standard | thorough |
|---|---|---|---|
| LSTM | 0.831 | **0.836** | 0.826 |
| GRU | 0.831 | 0.836 | **0.841** |
| BiGRU+Attention | 0.821 | 0.826 | 0.829 |

### Faz 4 (Flat ML) ile Karsilastirma

| Model | AUROC | AUPRC | Sens@Spec=0.85 |
|---|---|---|---|
| XGBoost (h=6) | 0.822 | 0.177 | 0.568 |
| Random Forest (h=6) | 0.824 | 0.194 | 0.608 |
| **LSTM (quick)** | **0.831** | **0.287** | **0.635** |
| **GRU (quick)** | **0.831** | **0.276** | **0.657** |
| **GRU (thorough)** | **0.841** | 0.290 | **0.663** |
| BiGRU+Attn (thorough) | 0.829 | 0.283 | 0.637 |

**Yorum**: DL modelleri zaten quick tier'da (sadece 10 epoch) flat ML modellerini
asarak AUROC'ta +0.007-0.009 kazanim saglamistir; thorough’ta **GRU AUROC=0.841** ile
en iyi sonuc elde edildi (XGB=0.822’ye gore +0.019). Daha belirgin fark AUPRC'da:
LSTM (standard) %70’e yakin oranda flat ML’e gore daha yuksek. Buyuk LSTM (hidden=128)
bu veri setinde standard’dan zayif kaldi; tier secimi model-mimariye gore ayarlanmali.

### Attention Analizi

BiGRU+Attention modeli 24 saatlik pencere boyunca odaklanma dagiliminii gondermektedir.
Test setindeki pozitif hastalarda model **son saatlere** (saat 22-24) daha fazla agirlik
vermekte, bu da yeni olcumlerin karar icin daha belirleyici oldugunu gostermektedir.

- Quick tier ornek: en yogun 3 saat [24, 23, 22] (agirliklar ~0.059, 0.057, 0.053)
- Thorough BiGRU: ayni bolge daha keskin (ornek ort. agirliklar ~0.27, 0.17, 0.09) — son saatlere odak guclenmis

### Grafikler (tier basina 8 PNG)

Her tier icin: `grafik_diagramlar/{quick,standard,thorough}/` altinda
`train_curves_*`, `confusion_matrix_*`, `attention_heatmap_bigru.png`,
`dl_metric_comparison.png`.

## Backend Entegrasyonu

- `POST /predict/window` endpointi eklendi (`backend/app/main.py`)
- 3 DL modeli lazy-load ile yuklenir (`backend/app/services/inference_registry.py`)
- `window_thresholds.json` (thorough sonrasi): LSTM=0.372, GRU=0.611, BiGRU+Attn=0.481
- Model dosyalari: `backend/artifacts/models/{lstm,gru,bigru_attn}.pt`
- BiGRU+Attn 24-uzunluk `attention_weights` dondurur; LSTM/GRU icin `null`
- Curl smoke test: HTTP 200 — 3 model + attention_weights dolu

## Sorunlar / Cozumler

1. **IndexError: arrays used as indices must be of integer type**
   - Neden: `np.array([...])` bos liste oldugunda float64 dtype doner.
   - Cozum: `dtype=np.intp` eklendi.

2. **Val/test=0 pencere (windows_train.npz sadece egitim hastalarini icerir)**
   - Neden: Faz 3'te windows sadece train hastalar icin kaydedilmis.
   - Cozum: `processed_setAB.csv`'den val/test hastalar icin pencereler dinamik
     olarak uretildi (`_build_windows_from_df`). Bu Faz 3 ile tutarli.

## Kararlar

- Backend `/predict/window` **thorough** agirliklariyla guncel: `lstm.pt`, `gru.pt`,
  `bigru_attn.pt` ve `window_thresholds.json` en son thorough kosusundan.
- En iyi test AUROC: **GRU 0.841**; LSTM icin en iyi tablo **standard** tier (0.836);
  tezde tier karsilastirmasi tablo ile sunulur.
- BiGRU+Attn attention interpretability icin korunur.
- `/predict/window` 3 modeli dondurur; `attention_weights` yalnizca BiGRU icin dolu.
- Frontend TypeScript stub'lari asagida belgelenmis; Faz 8/9’da uygulanacak.

## Tezde Karsiligi

- Bolum 6 (Derin Ogrenme Modelleri)
- Bolum 6.4 (Attention Mekanizmasi Analizi)
- Tablo: 3-tier DL vs Faz 4 flat ML karsilastirmasi

---

## Frontend Entegrasyonu (Faz 8/9 icin TypeScript Stub)

```typescript
// frontend/src/lib/api.ts icine eklenecek

export interface WindowModelResult {
  model_id: string;
  model_name: string;
  risk_score: number;      // 0.0 – 1.0
  alert: boolean;
  threshold: number;
  attention_weights: number[] | null;  // 24 timestep, BiGRU icin
}

export interface WindowPredictionResponse {
  models: WindowModelResult[];
  window_shape: [number, number];  // [24, 18]
}

// Kullanim ornegi:
// const result = await fetch('/predict/window', {
//   method: 'POST',
//   headers: {'Content-Type': 'application/json'},
//   body: JSON.stringify({ snapshot: patientData, repeat_hours: 24 })
// }).then(r => r.json() as WindowPredictionResponse);

// Attention heatmap icin:
// const bigruResult = result.models.find(m => m.model_id === 'bigru_attn');
// const attnWeights = bigruResult?.attention_weights;  // number[24]
```
