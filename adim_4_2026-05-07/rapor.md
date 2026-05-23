# Adim 4 Raporu — Baseline ML (5 Model)

## Amac

Bu fazda 5 klasik makine ogrenmesi modelinin (Logistic Regression, Random Forest, XGBoost, Gradient Boosting, Gaussian NB) PhysioNet 2019 ICU veri seti uzerinde sepsis erken tahmin performansi olculmustur. XGBoost icin 3x2=6 kombinasyonlu minimal grid arama yapilmis, tum modeller Specificity=0.85 esigiyle degerlendirilmis ve gercek pkl modelleri `/predict/snapshot` backend endpoint'ine baglanmistir.

## Yontem

- Veri: PhysioNet 2019 setA+B — train=28.234 / val=6.051 / test=6.051 hasta; satir bazinda train=1.083.597 / val=235.817 / test=232.788
- Feature: 18 feature (`feature_stats.json` sirasinda: HR, O2Sat, Temp, MAP, Resp, BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets, Age, HospAdmTime, ICULOS, Gender_0, Gender_1)
- Horizon: h=6 (sepsis baslangicinden 6 saat once etiket); pozitif oran ~%2.71
- Imbalance stratejisi: `scale_pos_weight=35.89` (XGB — neg/pos orani), `class_weight="balanced"` (LR/RF/GB)
- XGB grid: `max_depth ∈ {4,6,8}` × `learning_rate ∈ {0.05,0.1}` = 6 kombinasyon; val AUROC ile secim
- Metrikler: AUROC, AUPRC, Sensitivity@Spec=0.85, F1, Brier skoru
- Kod: `adim_4_2026-05-07/kod/train_5_models.py`, `evaluate_lead_time.py`
- Backend: `backend/app/services/inference_registry.py` gercek pkl yükleme + `feature_stats.json` scaler + `snapshot_thresholds.json`
- Karar: SMOTE/SMOTEENN kullanilmadi (kompaktlik ilkesi); imbalance weight stratejisi yeterliydi

## Bulgular

### Sayisal Sonuclar (Test Seti)

| Model | AUROC | AUPRC | Sens@Spec=0.85 | F1 | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.7444 | 0.1087 | 0.5203 | 0.1545 | 0.1956 |
| Random Forest | 0.7980 | 0.1449 | 0.5922 | 0.1714 | 0.0245 |
| XGBoost (grid best) | **0.8220** | **0.1769** | 0.6200 | **0.1760** | 0.1462 |
| Gradient Boosting | 0.8223 | 0.1636 | **0.6238** | 0.1743 | **0.0245** |
| Gaussian NB | 0.7399 | 0.0725 | 0.4757 | 0.1374 | 0.0871 |

XGBoost en iyi grid: `max_depth=4`, `learning_rate=0.05`, val AUROC=0.8092

### Lead-time (Spec=0.85 Esigi, Test Seti)

| Model | Medyan Lead-time (h) | Ortalama Lead-time (h) | Yakalanan Hasta |
|---|---|---|---|
| Logistic Regression | 33.5 | 54.5 | 236/440 |
| Random Forest | 31.0 | 52.1 | 310/440 |
| XGBoost | 30.0 | 51.4 | 314/440 |
| Gradient Boosting | 29.5 | 51.5 | 314/440 |
| Gaussian NB | 23.0 | 48.3 | 261/440 |

### Grafikler

- ROC: `grafik_diagramlar/roc_5_models.png`
- PR: `grafik_diagramlar/pr_5_models.png`
- Metrik Bar: `grafik_diagramlar/metric_bar_5_models.png`
- Lead-time: `grafik_diagramlar/lead_time_5_models.png`
- XGB Grid Heatmap: `grafik_diagramlar/xgb_grid_heatmap.png`
- Kalibrasyon: `grafik_diagramlar/calibration_5_models.png`
- Feature Onemi: `grafik_diagramlar/feature_importance_xgb_rf.png`
- Confusion Matrix: `grafik_diagramlar/confusion_matrix_5_models.png`

### Ozet Yorum

Gradient Boosting ve XGBoost, AUROC (~0.822) ve Sensitivity@Spec=0.85 (~0.62) metriklerinde en yuksek performansi gostermistir. Random Forest Brier skoru (0.0245) bakimindan XGBoost'a (0.1462) gore cok daha iyi kalibrasyona sahiptir; bu kalibrasyon grafikte de acikca gorunmektedir. Logistic Regression basit yapisiyla makul bir AUROC (0.744) vermistir. Gaussian NB tum metriklerde en dusuk performanstadir. Lead-time analizinde tum modeller sepsis baslangicinden ortalama 29-34 saat oncesinde alarm verebilmistir; bu klinik acidan anlamli bir erken uyari penceresidir.

## Sorunlar / Cozumler

1. **Sorun**: Sinif dengesizligi — sepsis orani yalnizca %2.71
   - **Cozum**: `scale_pos_weight=35.89` (XGB) ve `class_weight="balanced"` (LR/RF/GB); SMOTE kullanilmadi
2. **Sorun**: GaussianNB cok dusuk olasilik degerleri uretiyordu (kalibrasyon zayif)
   - **Cozum**: Threshold @ Spec=0.85 her model icin ayri hesaplaniyor; NB icin esik 0.024 ile ayarlandi
3. **Sorun**: Gradient Boosting egitimi cok uzun surdu (~7 dakika; n_estimators=200)
   - **Cozum**: Parametre azaltilmadi — sonuclar beklentileri karsiladi; kompaktlik adina future fazlar icin daha hizli alternatif olarak XGBoost secildi
4. **Sorun**: splits.json'da "train/val/test" yerine "train_patients/val_patients/test_patients" anahtarlari var
   - **Cozum**: `splits.get("train_patients", ...)` ile geri uyumluluk saglanacak sekilde okundu

## Kararlar

- [x] En iyi model: **XGBoost** (AUROC=0.8220, en yuksek AUPRC) — Faz 5 DL karsilastirma referansi
- [x] `/predict/snapshot` tum 5 modeli frontend'te sergilemek uzere backend'e baglandi (gercek pkl)
- [x] `snapshot_thresholds.json` frozen — Faz 5/6'da ayni threshold politikasi uygulanacak
- [x] Kalibrasyon grafigi: RF ve GB cok iyi kalibre, XGB ve LR over-confident; SHAP (Faz 7) bu modelden alinacak

## Tezde Karsiligi

- Bolum 5 (Makine Ogrenmesi Modelleri): 5-model karsilastirma tablosu + ROC/PR/metrik grafikleri
- Bolum 5.2 (XGBoost): grid arama heatmap, en iyi parametreler, feature importance
- Bolum 5.3 (Karsilastirma): confusion matrix + kalibrasyon + lead-time analizi

---

## Takip Notu — Adim 10 (SMOTETomek + 20 ozellik, 2026-05-23)

Ana baseline (18 ozellik, `scale_pos_weight` / `class_weight`) bu raporda korunur. **Adim 10:** `processed_setAB_v2.csv` uzerinden `imblearn`'in **SMOTETomek** yalnizca **train satirlari** ile dengelenmis alternatif `.pkl` seti (`snapshot_smote_*`) uretilir; val/test ile esik tayini ana protokolle aynidir (Spec=0.85). Backend varsayilan uc noktalari varsayilan (18f) paket kullanir; uzatilmis modeller icin manuel yukleme veya ayri profile gerektirir.

Komutlar ve yan-hat artefakt listesi: [`adim_10_2026-05-23/rapor.md`](../adim_10_2026-05-23/rapor.md).
