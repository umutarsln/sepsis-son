# Metrik Karsilastirma Raporu (early-detection vs sepsis-son)

Test pozitif orani (h=6 HorizonLabel): **2.71%**

## Metrik setleri

| Metrik | early-detection | sepsis-son | Esik bagimli? |
|---|---|---|---|
| AUC-ROC | Evet | auroc | Hayir |
| AUPRC | Evet | auprc | Hayir |
| Accuracy | Evet | accuracy (raporda yok) | Evet |
| Precision | Evet | precision (raporda yok) | Evet |
| Recall | Evet | recall / sens_at_spec85 | Evet |
| F1 | Evet | f1 | Evet |
| Specificity | Evet | specificity (raporda yok) | Evet |
| Brier | Hayir | brier | Hayir |
| MAE / RMSE | Evet | **Kullanmiyoruz** | Evet (anlamsiz*) |
| Sens@Spec=0.85 | Hayir | sens_at_spec85 | Evet |
| Lead-time | Hayir | **Bizde var** | — |

*MAE/RMSE ikili siniflandirmada klinik yorum zayif.

## XGBOOST

### Olasilik metrikleri (esikten bagimsiz) — test, h=6

| Kaynak | AUC-ROC | AUPRC |
|---|---:|---:|
| early-detection ref (val, h=0) | 0.958 | 0.651 |
| **bizim model (test, h=6)** | **0.826** | **0.180** |

### Esik etkisi (aynı model, test h=6)

| Metrik | early @0.5 | bizim @Spec85 (thr=0.511) | early ref @~0.5 |
|---|---:|---:|---:|
| Accuracy | 0.837 | 0.845 | 0.920 |
| Precision | 0.100 | 0.104 | 0.152 |
| Recall | 0.631 | 0.622 | 0.872 |
| F1 | 0.173 | 0.178 | 0.259 |
| Specificity | 0.843 | 0.851 | 0.920 |
| Brier | — | 0.139 | — |

Confusion @0.5: TP=3976 FP=35657 TN=190829 FN=2326
Confusion @Spec85: TP=3918 FP=33786 TN=192700 FN=2384

## RANDOM_FOREST

### Olasilik metrikleri (esikten bagimsiz) — test, h=6

| Kaynak | AUC-ROC | AUPRC |
|---|---:|---:|
| early-detection ref (val, h=0) | 0.972 | 0.607 |
| **bizim model (test, h=6)** | **0.814** | **0.151** |

### Esik etkisi (aynı model, test h=6)

| Metrik | early @0.5 | bizim @Spec85 (thr=0.463) | early ref @~0.5 |
|---|---:|---:|---:|
| Accuracy | 0.877 | 0.846 | 0.987 |
| Precision | 0.120 | 0.104 | 0.627 |
| Recall | 0.560 | 0.620 | 0.515 |
| F1 | 0.198 | 0.179 | 0.566 |
| Specificity | 0.886 | 0.852 | 0.995 |
| Brier | — | 0.133 | — |

Confusion @0.5: TP=3528 FP=25761 TN=200725 FN=2774
Confusion @Spec85: TP=3906 FP=33528 TN=192958 FN=2396

## Kullanmadigimiz / yorumlamadigimiz metrikler

### Onlarin kullandigi, bizde raporlanmayan
- **Accuracy**: Dengesiz veride (~97% negatif) yuksek Accuracy yanıltıcı; RF ref **98.7%**
- **MAE / RMSE**: Ikili hedefe regresyon hatasi; klinik anlam zayif
- **Specificity @0.5**: Onlar raporluyor; biz Spec85 politikasinda specificity'yi **>=0.85** olarak sabitliyoruz

### Bizim kullandigimiz, onlarin kullanmadigi
- **Brier score**: Kalibrasyon kalitesi (RF bizde 0.13, XGB 0.14)
- **Sens@Spec=0.85**: Klinik esik politikasi — recall'u sabit specificity altinda raporlar
- **Lead-time**: Erken uyari suresi (medyan ~30h) — early-detection'da yok

## Neden farkli gorunuyor?

1. **AUROC/AUPRC**: Farkli gorev (h=0 vs h=6) + split + feature; esikten bagimsiz ama dagilim farkli
2. **Recall**: Onlar XGB ref **87%** @0.5 (cok FP); biz **62%** recall @Spec85 (daha az FP)
3. **Accuracy/Precision**: Onlarin yuksek Accuracy, dusuk precision + agresif recall kombinasyonu
4. **F1**: Farkli esik → XGB F1 ref 0.26 @0.5 vs biz 0.18 @Spec85; ayni esikte karsilastirma gerekir
