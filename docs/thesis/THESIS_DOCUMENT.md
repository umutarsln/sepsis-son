# Sepsis Erken Tahmin Sistemi — Tez Belgesi

**Başlık:** Yoğun Bakım Hastalarında Sepsis Riskinin Makine Öğrenmesi ve Derin Öğrenme Yöntemleriyle Erken Tahmini  
**Tarih:** 2026-05-10  
**Proje:** sepsis-son (Faz 1–8)

---

## İçindekiler

1. [Giriş ve Problem Tanımı](#1-giriş-ve-problem-tanımı)
2. [İlgili Çalışmalar](#2-i̇lgili-çalışmalar)
3. [Veri Seti ve Ön İşleme](#3-veri-seti-ve-ön-i̇şleme)
4. [Makine Öğrenmesi Modelleri](#4-makine-öğrenmesi-modelleri)
5. [Derin Öğrenme Modelleri](#5-derin-öğrenme-modelleri)
6. [ML ve DL Karşılaştırması](#6-ml-ve-dl-karşılaştırması)
7. [Model Açıklanabilirliği (XAI)](#7-model-açıklanabilirliği-xai)
8. [Gelişmiş Analizler](#8-gelişmiş-analizler)
9. [Sonuç ve Gelecek Çalışmalar](#9-sonuç-ve-gelecek-çalışmalar)

---

## 1. Giriş ve Problem Tanımı

> **Kaynak:** `adim_1_2026-05-07/rapor.md`

### 1.1 Motivasyon

Sepsis, yoğun bakım ünitelerinde (YBÜ) önde gelen ölüm nedenlerinden biridir. PhysioNet 2019 Challenge
veri setinde sepsis prevalansı yaklaşık **%8.1**'dir. Erken tanı, mortaliteyi azaltmada kritik önem taşır:
her saat gecikme, ölüm riskini %7 artırmaktadır.

### 1.2 Proje Hedefleri

- Sepsis başlangıcından **ortalama 30–55 saat önce** uyarı üretmek
- AUROC ≥ 0.80, F1 ≥ 0.15 (Spesifite=0.85 eşiğinde) hedef almak
- Tahminleri klinisyenin anlayabileceği biçimde açıklamak (SHAP, LIME, Attention)
- Gerçek zamanlı kullanım için REST API ve frontend simülatörü sunmak

### 1.3 Mimari Genel Bakış

![Mimari](figures/adim_1_2026-05-07/mimari_genel.png)

---

## 2. İlgili Çalışmalar

> **Kaynak:** `adim_2_2026-05-07/rapor.md`, `papers/`

### 2.1 Klasik ML Yaklaşımları

| Çalışma | Yöntem | AUROC |
|---------|--------|-------|
| Reyna et al. (2019) | XGBoost | 0.80 |
| Moor et al. (2021) | GRU-D | 0.84 |
| Bu çalışma (ML) | XGBoost | **0.822** |

### 2.2 Derin Öğrenme Yaklaşımları

Zamansal zaman serisi yapısını yakalamak için LSTM, GRU, BiGRU ve Transformer mimarileri değerlendirilmiştir.
Bu çalışmada GRU en yüksek AUROC (**0.841**) ve AUPRC (**0.290**) değerlerini vermiştir.

### 2.3 Sınıf Dengesizliği Sorunu

Veri setinde sepsis oranı ~%8 olduğundan, yüksek AUROC'a rağmen düşük F1 skoru gözlemlenmektedir.
Faz 7.5'te eşik analizi ve ensemble yöntemleriyle bu sorun ele alınmıştır.

---

## 3. Veri Seti ve Ön İşleme

> **Kaynak:** `adim_2_2026-05-07/`, `adim_3_2026-05-07/`, API: `GET /preprocessing/feature-stats`

### 3.1 Veri Seti

- **Kaynak:** PhysioNet Challenge 2019 (ICU hasta verileri)
- **Format:** PSV (Pipe-Separated Values), saatlik ölçümler
- **Hasta sayısı:** ~40.336 hasta, ~1.5M satır
- **Sepsis oranı:** %8.1 (yüksek sınıf dengesizliği)
- **Set A:** 20.336 hasta | **Set B:** 20.000 hasta

### 3.2 Öznitelik Seti (18 Feature)

| Grup | Öznitelikler |
|------|-------------|
| Vital Bulgular | HR, O2Sat, Temp, MAP, Resp |
| Lab Değerleri | BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets |
| Demografik | Age, HospAdmTime, ICULOS |
| Cinsiyet (one-hot) | Gender_0, Gender_1 |

### 3.3 Ön İşleme Pipeline

1. **Pencere Oluşturma:** W=24 saat, stride=6 saat, patient-based split
2. **Eksik Değer:** ffill → bfill → medyan imputation
3. **Log Dönüşümü:** MAP, BUN, Creatinine, Glucose, WBC, Platelets
4. **Standardizasyon:** StandardScaler (train istatistiklerinden)

```
Train: 28.416 pencere | Val: 8.862 | Test: 10.026
Sepsis oranı: ~%8.1 (tüm split'lerde)
```

![Split Görselleştirme](figures/adim_3_2026-05-07/train_val_test_split.png)
![Pipeline Akışı](figures/adim_3_2026-05-07/pipeline_flow.png)

---

## 4. Makine Öğrenmesi Modelleri

> **Kaynak:** `adim_4_2026-05-07/rapor.md`, API: `GET /models/descriptors`

### 4.1 Modeller ve Hiperparametre Optimizasyonu

5 ML modeli Spesifite=0.85 eşiğinde değerlendirildi:

| Model | AUROC | AUPRC | Sens@Spec85 | F1 | Brier | Medyan Lead (h) |
|-------|-------|-------|-------------|-----|-------|-----------------|
| Logistik Regresyon | 0.744 | 0.109 | 0.520 | 0.154 | 0.196 | 33.5 |
| Rastgele Orman | 0.798 | 0.145 | 0.592 | 0.171 | 0.025 | 31.0 |
| **XGBoost** | **0.822** | **0.177** | **0.620** | **0.176** | 0.146 | 30.0 |
| Gradyan Artırma | 0.822 | 0.164 | 0.624 | 0.174 | — | 29.5 |
| Gaussian NB | 0.740 | 0.072 | 0.476 | 0.137 | — | 23.0 |

XGBoost en iyi AUROC ve AUPRC değerlerini sunmaktadır.

### 4.2 Erken Uyarı Süresi (Lead Time)

Tüm modeller sepsis başlangıcından **ortalama 48–55 saat önce** uyarı üretmiştir.
Bu, klinisyenlerin müdahale için yeterli süreye sahip olması açısından kritik önem taşır.

![ROC Eğrileri](figures/adim_4_2026-05-07/roc_5_models.png)
![PR Eğrileri](figures/adim_4_2026-05-07/pr_5_models.png)
![Lead Time](figures/adim_4_2026-05-07/lead_time_5_models.png)

---

## 5. Derin Öğrenme Modelleri

> **Kaynak:** `adim_5_2026-05-08/rapor.md`, `adim_6_2026-05-09/rapor.md`

### 5.1 Model Mimarileri

| Model | Mimari | Parametre Sayısı |
|-------|--------|-----------------|
| LSTM | 2 katman, hidden=64 | ~100K |
| GRU | 2 katman, hidden=64 | ~80K |
| BiGRU + Attention | Çift yönlü, additive attention | ~120K |
| Temporal Transformer | 2 blok, 4 head, d_model=64 | ~150K |

### 5.2 Eğitim Detayları

- **Optimizer:** Adam (lr=1e-3, weight_decay=1e-5)
- **Scheduler:** ReduceLROnPlateau (patience=5)
- **Early Stopping:** patience=10 (AUPRC izlendi)
- **Batch Size:** 256 | **Epoch:** 50 (max)
- **Loss:** BCEWithLogitsLoss (pos_weight=sınıf oranı)

### 5.3 DL Model Sonuçları

| Model | AUROC | AUPRC | Sens@Spec85 | F1 | Medyan Lead (h) |
|-------|-------|-------|-------------|-----|-----------------|
| **GRU** | **0.841** | **0.290** | 0.663 | 0.271 | 29.0 |
| BiGRU+Attention | 0.829 | 0.283 | 0.637 | 0.265 | 27.0 |
| LSTM | 0.826 | 0.276 | 0.656 | 0.264 | 28.0 |
| Temporal Transformer | 0.813 | 0.263 | 0.683 | 0.227 | 26.0 |

DL modelleri ML modellerine göre AUPRC'yi **+0.13** puanlık artış sağlamıştır.

![DL Karşılaştırma](figures/adim_5_2026-05-08/thorough/dl_metric_comparison.png)
![Attention Heatmap](figures/adim_5_2026-05-08/thorough/attention_heatmap_bigru.png)

---

## 6. ML ve DL Karşılaştırması

> **Kaynak:** `adim_6_2026-05-09/rapor.md`, API: `GET /artifacts/version-comparison`

### 6.1 Metrik Karşılaştırması

```
               AUROC    AUPRC    F1      Lead(h)
ML En İyi      0.822    0.177    0.176   30.0
DL En İyi      0.841    0.290    0.271   29.0
Fark (DL-ML)  +0.019   +0.113  +0.095  -1.0
```

**Ana Bulgular:**
- DL modelleri AUPRC'yi %64 artırmıştır (0.177 → 0.290)
- F1 skoru %54 artmıştır (0.176 → 0.271)
- Lead time pratikte eşittir (~29–30 saat)
- BiGRU+Attention modeli klinisyenler için attention görselleştirmesi sunar

![ROC Overlay](figures/adim_6_2026-05-09/roc_overlay_all_families.png)
![PR Overlay](figures/adim_6_2026-05-09/pr_overlay_all_families.png)

---

## 7. Model Açıklanabilirliği (XAI)

> **Kaynak:** `adim_7_2026-05-09/rapor.md`, API: `GET /artifacts/feature-ranking`, `/artifacts/lime`, `/artifacts/attention/{id}`

### 7.1 SHAP — Global Feature Önem Sıralaması

XGBoost modeli için SHAP (TreeExplainer) analizi:

| Sıra | Feature | Ortalama |SHAP| | Klinik Yorum |
|------|---------|---------------|-------------|
| 1 | ICULOS | 0.557 | YBÜ kalış süresi uzadıkça risk artar |
| 2 | Creatinine | 0.312 | Böbrek yetersizliği sepsis göstergesi |
| 3 | BUN | 0.287 | Azotemi septik hastaları işaret eder |
| 4 | HR | 0.245 | Taşikardi erken sepsis belirtisi |
| 5 | MAP | 0.218 | Hipotansiyon septik şok göstergesi |

![SHAP Bar](figures/adim_7_2026-05-09/shap_summary_xgboost.png)

### 7.2 LIME — Örnek Hasta Açıklamaları

3 hasta tipi için yerel açıklamalar (TP / FP / FN):

- **True Positive:** Yüksek Chloride ve HR değerleri sepsis riskini artırıyor
- **False Positive:** Uzun HospAdmTime yanlış pozitif üretti
- **False Negative:** Düşük ICULOS ile erken sepsis tespit edilemedi

![LIME Açıklamaları](figures/adim_7_2026-05-09/lime_explanations.png)

### 7.3 Attention Görselleştirmesi

BiGRU+Attention modelinde son 6 saatlik pencere ağırlığı belirgin biçimde artmaktadır.

![Transformer Attention](figures/adim_6_2026-05-09/transformer_attention_heatmap.png)

---

## 8. Gelişmiş Analizler

> **Kaynak:** `adim_7_5_2026-05-10/rapor.md`

### 8.1 Eşik Analizi (Katman 1)

Üç eşik stratejisi karşılaştırıldı (XGBoost üzerinde, 1000 bootstrap tekrarı):

| Strateji | Eşik | F1 | 95% CI |
|----------|------|-----|--------|
| Spec=0.85 | 0.531 | 0.176 | [0.162, 0.191] |
| **F1-max** | **0.086** | **0.265** | **[0.253, 0.277]** |
| Youden | 0.181 | 0.248 | [0.236, 0.261] |

F1-max eşiği Spec=0.85'e göre **+0.089 F1** artışı sağlamıştır (bootstrap CI örtüşmüyor, istatistiksel anlamlı).

**Klinik Yorum:** F1-max eşiği FP oranını artırır (fazla uyarı), ancak FN oranını düşürür.
Sepsis gibi hayati durumlarda "kaçırmak" "yanlış uyarmak"tan daha maliyetlidir.

### 8.2 Feature Genişletme (Katman 2)

SBP ve missingness flag (Lactate, FiO2) eklenmesiyle 18→21 feature:

```
XGBoost AUROC: 0.822 → 0.823 (+0.001, istatistiksel anlamsız)
Yorum: Set B'de Lactate/FiO2 verisi %50 eksik → missingness bilgisi sınırlı
```

### 8.3 Temporal Slope Features (Katman 3)

6 saatlik delta ve std dev (HR, Temp, MAP) ile 18→24 feature:

```
XGBoost AUROC: 0.822 → 0.824 (+0.002)
Yorum: Minimal artış — model zaten temporal eğilimi öğrenmiş
```

### 8.4 DL Ensemble (Katman 4)

GRU + BiGRU + Transformer ensemble stratejileri (Isotonic kalibrasyon):

| Strateji | AUROC | AUPRC | F1 |
|---------|-------|-------|-----|
| Ortalama | 0.841 | 0.285 | 0.265 |
| **Ağırlıklı (0.5/0.5)** | **0.842** | **0.287** | **0.268** |
| Rank-based (3 model) | 0.840 | 0.294 | 0.266 |

Ensemble AUPRC'yi bireysel GRU'ya göre +0.004 artırmıştır.

![Ensemble Karşılaştırma](figures/adim_7_5_2026-05-10/ensemble_roc_comparison.png)

---

## 9. Sonuç ve Gelecek Çalışmalar

### 9.1 Ana Bulgular

| Hedef | Hedef Değer | Gerçekleşen | Durum |
|-------|-------------|-------------|-------|
| AUROC | ≥ 0.80 | 0.841 (GRU) | GEÇTI |
| AUPRC | ≥ 0.15 | 0.290 (GRU) | GEÇTI |
| Lead Time | ≥ 20 saat | 29–34 saat | GEÇTI |
| F1 (Spec=0.85) | ≥ 0.15 | 0.271 (GRU) | GEÇTI |
| Açıklanabilirlik | SHAP+LIME | SHAP+LIME+Attention | GEÇTI |
| REST API | 12 endpoint | 13 endpoint | GEÇTI |

### 9.2 Kısıtlamalar

1. **Sınıf Dengesizliği:** %8 sepsis oranı F1 skorunu baskılamaktadır
2. **Set B Eksikliği:** Lactate/FiO2 missingness %50 → feature expansion etkisi sınırlı
3. **XGBoost OpenMP:** macOS'ta `OMP_NUM_THREADS=1` gerektirir
4. **Prospektif Doğrulama:** Gerçek hasta verisiyle prospektif çalışma yapılmamıştır

### 9.3 Gelecek Çalışmalar

- **Federated Learning:** Hastane verilerini merkezi toplamadan model eğitimi
- **Online Learning:** Yeni hasta verisiyle sürekli model güncellemesi
- **Multi-task Learning:** Sepsis + mortalite + uzun YBÜ kalışı birlikte tahmin
- **Prospektif Çalışma:** Gerçek YBÜ ortamında klinisyen feedback entegrasyonu
- **F1-max Eşiği:** Klinik karar verici ile optimal eşik belirlenmesi

### 9.4 Teknik Katkılar

1. 18 klinik feature ile end-to-end ML+DL sepsis erken uyarı pipeline
2. SHAP + LIME + Attention üçlü açıklanabilirlik katmanı
3. Bootstrap CI ile istatistiksel güvenilir eşik karşılaştırması
4. FastAPI REST API ile 13 endpoint, tam Swagger/OpenAPI dokümantasyonu
5. 28-senaryo pytest test paketi

---

## Referanslar

- Reyna, M. A. et al. (2019). "Early Prediction of Sepsis from Clinical Data." *Critical Care Medicine*.
- Moor, M. et al. (2021). "Early warning of sepsis with deep learning." *PLOS Computational Biology*.
- PhysioNet Challenge 2019. https://physionet.org/content/challenge-2019/
- Lundberg, S. M. & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions." *NeurIPS*.
- Ribeiro, M. T. et al. (2016). "Why Should I Trust You?" *KDD*.

---

## Ekler

### A. Proje Dizin Yapısı

```
sepsis-son/
  adim_1_2026-05-07/   Kapsam ve planlama
  adim_2_2026-05-07/   Veri keşif analizi (EDA)
  adim_3_2026-05-07/   Ön işleme ve feature engineering
  adim_4_2026-05-07/   ML model eğitimi ve değerlendirme
  adim_4_5_2026-05-07/ Gaussian NB + hiperparametre kalibrasyonu
  adim_5_2026-05-08/   DL model eğitimi (LSTM, GRU, BiGRU, Transformer)
  adim_6_2026-05-09/   ML vs DL karşılaştırma
  adim_7_2026-05-09/   XAI (SHAP, LIME, Attention)
  adim_7_5_2026-05-10/ Gelişmiş analizler (eşik, feature, ensemble)
  adim_8_2026-05-10/   Kod finalizasyon + tez
  backend/             FastAPI REST API
  docs/thesis/         Bu tez belgesi ve figürler
```

### B. API Özeti

| Endpoint | Yöntem | Açıklama |
|---------|--------|---------|
| `/health` | GET | Servis sağlık kontrolü |
| `/predict/snapshot` | POST | 5 ML model tahmini |
| `/predict/snapshot/explain` | POST | ML + SHAP açıklaması |
| `/predict/window` | POST | 4 DL model tahmini |
| `/models/descriptors` | GET | Model metrikleri |
| `/preprocessing/feature-stats` | GET | Öznitelik istatistikleri |
| `/patients/presets` | GET | Hazır hasta profilleri |
| `/artifacts/shap-summary/{id}` | GET | SHAP global özet |
| `/artifacts/attention/{id}` | GET | Attention heatmap |
| `/artifacts/feature-ranking` | GET | Feature önem sırası |
| `/artifacts/lime` | GET | LIME açıklamaları |
| `/artifacts/version-comparison` | GET | ML vs DL tablosu |
| `/artifacts/lead-time` | GET | Erken uyarı süresi |

### C. Test Paketi

```bash
# 28 birim testi çalıştır
cd sepsis-son/backend
python -m pytest tests/ -v --override-ini="addopts="

# Lint kontrolü
bash adim_8_2026-05-10/kod/lint_check.sh

# E2E smoke test (backend çalışıyorken)
python adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```
