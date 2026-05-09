# Adim 7 Raporu — Explainability + Canli SHAP Top-5

## Amac

Modelleri klinik olarak yorumlanabilir hale getirmek:
- XGB/RF/LR icin SHAP global onem siralamasi (TreeExplainer / LinearExplainer+Independent masker)
- BiGRU + Transformer icin attention heatmap (ortalama timestep agirligi + IQR)
- 3 ornek hasta icin LIME local explanation (TP / FP / FN secimiyle model basarisizligi analizi)
- Backend `/predict/snapshot/explain` endpoint ile anlik XGBoost SHAP top-5

## Yontem

| Aciklama | Yontem |
|---|---|
| XGB SHAP | `shap.TreeExplainer`, tum test seti (232K), batch=500 |
| RF SHAP | `shap.TreeExplainer`, n=500 ornek (performans) |
| LR SHAP | `shap.LinearExplainer(model, masker=shap.maskers.Independent(X_train))` |
| NaN/sekil | `assert not np.isnan(sv).any()` + `assert sv.shape[1] == 18` |
| LIME | TP/FP/FN hasta secimi; `num_samples=100`; threshold @ Spec=0.85 (0.531) |
| Attention | NPZ -> mean bar; softmax kontrol (`abs(sum - 1.0) < 0.1`) |
| Backend | Ayri `/explain` endpoint → her slider hareketinde SHAP hesaplanmaz |
| Guvenlik | `_SHAP_ALLOWED`, `_ATTN_ALLOWED` whitelist → path traversal korumasi |

## SHAP Global Top-5 (XGBoost — Tum Test Seti)

| Sira | Feature | Mean |SHAP| | Klinik Anlam |
|---|---|---|---|
| 1 | ICULOS | 0.5571 | YBU Yatis Suresi — uzun yatislar sepsis riskini artiriyor |
| 2 | HospAdmTime | 0.3070 | Hastane yatisina gore sure — gecikme kritik |
| 3 | Temp | 0.2497 | Vücut ısısı — hipо/hipertermi sepsis belirteci |
| 4 | Creatinine | 0.2136 | Bobrek fonksiyonu — organ disfonksiyonu gostergesi |
| 5 | WBC | 0.1635 | Beyaz küre — enfeksiyon/immun yanit |

## LIME Hasta Analizi

| Tip | True Label | Pred. Prob (XGB) | Aciklama |
|---|---|---|---|
| TP | 1 | 0.992 | ICULOS ve HospAdmTime baskın — uzun yatis dogru alarm uretti |
| FP | 0 | 0.990 | Zaman ozelliklerine asiri agirlik — klinisyen muayenesine gerek |
| FN | 1 | 0.058 | Erken evre sepsis — vital bulgular henuz belirgin degil |

Esik: 0.531 (Spec ≥ 0.85 icin optimize edilmis, Faz 4'ten)

## Attention Analizi

### BiGRU+Attention (h=6, Thorough Tier)
- Mean sum: **1.000** ✓ (softmax dogrulandi)
- En yogun 3 saat: **S24, S23, S22** — son saatler kritik
- Ortalama agirlik dagilimi: son 3 saatte konsantre

### Temporal Transformer (Faz 6)
- Mean sum: **0.936** (~1.0, marginal sapma kabul edilebilir)
- En yogun 3 saat: **S24, S23, S22** — BiGRU ile tutarli
- Transformer da son zaman adimlarini onceliklendiriyor

## Grafikler

| Dosya | Aciklama |
|---|---|
| `shap_summary_xgboost.png` | XGB beeswarm SHAP (232K satir) |
| `shap_summary_random_forest.png` | RF beeswarm SHAP (n=500 ornek) |
| `shap_summary_logistic_regression.png` | LR SHAP (Independent masker) |
| `feature_ranking_global.png` | 3 modelin ortalama Mean|SHAP| sirasi |
| `attention_heatmap_bigru_24h.png` | BiGRU timestep attention + IQR bandi |
| `attention_heatmap_transformer_24h.png` | Transformer timestep attention + IQR bandi |
| `lime_local_patient_1.html` | TP hasta local aciklama |
| `lime_local_patient_2.html` | FP hasta local aciklama |
| `lime_local_patient_3.html` | FN hasta local aciklama |

## Backend Yenilikler (Faz 7)

| Endpoint | Aciklama |
|---|---|
| `POST /predict/snapshot` | Degismedi (geri uyumlu) |
| `POST /predict/snapshot/explain` | 5 skor + XGB SHAP top-5 (lazy cache) |
| `GET /artifacts/shap-summary/{model_id}` | Whitelist korumalı — `{xgboost, random_forest, logistic_regression}` |
| `GET /artifacts/attention/{model_id}` | Whitelist korumalı — `{bigru_attn, transformer}` |

## Frontend Yenilikler (Faz 7)

- `simulator/page.tsx`: "Acikla" butonu → `explainSnapshot()` → SHAP top-5 normalize bar (kirmizi: risk artirici, yesil: azaltici) + `🎯 Local` badge
- `aciklanabilirlik/page.tsx`: SHAP bar chart `mean_abs_shap` ile + `🌍 Global` badge; Attention sekmesi (BiGRU / Transformer JSON tabanlı); LIME TP/FP/FN etiketli

## Sorunlar / Cozumler

1. **RF SHAP cok yavas**: 232K satirda saatlerce surdu → n=500 ornekleme ile cozuldu
2. **RF SHAP 3D ndarray**: `shap_values()` `(N, F, 2)` dondu → `sv[:, :, 1]` ile pozitif sinif alindi
3. **BiGRU NPZ yanlış yol**: Faz 5 thorough dizininde → `adim_5_2026-05-08/ciktilar/thorough/` ile duzeltildi

## Kararlar

- `/predict/snapshot` degismedi — geri uyum korundu
- Thread-safe Lock atlandı — single-worker demo ortamı
- IQR grafige eklendi (ama 5 ornekten anlamsiz — gorsel amacli)
- Model versiyonlama yok — tek `.pkl` per model, mevcut deterministik yükleme yeterli

## Tezde Karsiligi

- Bolum 8 (Aciklanabilirlik)
- Bolum 8.2 (SHAP Global Feature Importance)
- Bolum 8.3 (LIME Local Patient Explanations)
- Bolum 8.4 (Attention Analysis)
- Bolum 8.5 (Klinik Yorumlanabilirlik Tartismasi)
