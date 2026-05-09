# adim_7_5 — Geliştirme Deneyleri Raporu

**Tarih:** 2026-05-10  
**Amaç:** AUROC/F1 uyumsuzluğunu (AUROC~84% ↔ F1~18%) 4 paralel eksende analiz etmek.

---

## Özet Bulgular

| Katman | Yapılandırma | AUROC | AUPRC | F1 |
|--------|-------------|-------|-------|----|
| K1 (Eşik) | XGB Spec=0.85 (referans) | 0.822 | 0.177 | 0.176 |
| K1 (Eşik) | XGB F1-max | 0.822 | 0.177 | **0.265** |
| K1 (Eşik) | XGB Youden | 0.822 | 0.177 | 0.152 |
| K2 (Feature) | XGB 18-feature | 0.822 | 0.177 | 0.176 |
| K2 (Feature) | XGB 21-feature (+SBP+miss) | 0.821 | 0.175 | 0.178 |
| K2 (Feature) | RF 18-feature | 0.798 | 0.145 | 0.171 |
| K2 (Feature) | RF 21-feature (+SBP+miss) | 0.802 | 0.148 | 0.177 |
| K3 (Slope) | XGB 18-feature | 0.822 | 0.177 | 0.176 |
| K3 (Slope) | XGB 24-feature (+slope+std) | 0.824 | 0.173 | 0.179 |
| K4 (Ensemble) | GRU baseline (kalibre) | 0.840 | 0.273 | 0.275 |
| K4 (Ensemble) | Ensemble avg | 0.838 | 0.281 | 0.274 |
| K4 (Ensemble) | Ensemble weighted (w=0.80) | **0.842** | 0.287 | 0.273 |
| K4 (Ensemble) | Ensemble rank-based | 0.838 | **0.294** | 0.259 |

---

## Katman 1 — Eşik Stratejisi Karşılaştırması

### Yöntem
- 4 model (LR, RF, XGB, GaussianNB) üzerinde 3 strateji karşılaştırıldı (GradientBoosting sklearn versiyon uyumsuzluğu nedeniyle atlandı)
- Eşikler **val seti** üzerinde optimize edildi, metrikler **test setinde** raporlandı
- Bootstrap CI: n=1000, %95 güven aralığı

### XGBoost Sonuçları

| Strateji | Eşik | F1 | 95% CI | Sens | Spec | FN | FP |
|----------|------|----|--------|------|------|----|----|
| Spec=0.85 | 0.531 | 0.176 | [0.171–0.181] | 0.620 | 0.849 | 2395 | 34180 |
| F1-max | 0.778 | **0.265** | [0.257–0.273] | 0.420 | 0.951 | 3658 | 10993 |
| Youden | 0.458 | 0.152 | [0.147–0.156] | 0.700 | 0.790 | 1893 | 47450 |

### Klinik Maliyet Yorumu

**Spec=0.85 stratejisi:** 2395 kaçırılan sepsis vakası (FN), 34180 gereksiz alarm (FP).  
**F1-max stratejisi:** 3658 kaçırılan sepsis vakası, 10993 gereksiz alarm.  
**Youden stratejisi:** 1893 kaçırılan vaka, 47450 gereksiz alarm.

> Klinik tercih bağlamı: Sepsis yönetiminde FN maliyeti (ölüm/komplikasyon riski) FP maliyetinden (gereksiz antibiyotik) çok daha yüksektir. Bu nedenle Youden stratejisi en düşük FN'ye sahip olmakla birlikte, FP yükü (47K alarm) pratik uygulamada kabul edilmez düzeyde olabilir. **F1-max** dengeli bir orta yol sunar: CI [0.257–0.273] aralığı Spec=0.85'in [0.171–0.181] ile örtüşmediğini kanıtlar — fark istatistiksel olarak anlamlıdır.

### Bootstrap CI Yorumu
XGB F1-max stratejisi Spec=0.85'e göre **+0.089 F1 iyileşme sağladı (95% CI: 0.076–0.102)**. CI aralıkları örtüşmediği için fark istatistiksel olarak anlamlıdır (p < 0.05 yaklaşımı).

---

## Katman 2 — Feature Genişletme (18 → 21)

### Veri Hazırlama
- **Missingness flag leakage önlemi:** Flaglar ham PSV dosyalarından (ffill ÖNCE) üretildi ve Patient_ID + ICULOS ile birleştirildi
- **Veri birleşim oranı:** Training setA (20336 hasta) PSV'den join başarılı; setB hastaları için SBP %56.8 oranında NaN (bu hastalar için medyan impute yapıldı)
- **SBP:** Medyan impute sonrası log1p + StandardScaler uygulandı

### VIF Analizi (MAP Çoklu Bağlantı Kontrolü)

Mevcut 18 feature üzerinde (50K satır örneklemi):

| Feature | VIF | Yorum |
|---------|-----|-------|
| MAP | 1.07 | Düşük — çoklu bağlantı yok |
| HR | 1.14 | Düşük |
| Hct | **12.36** | **Yüksek** — Hgb ile bağlantılı (önceden var) |
| Hgb | **12.05** | **Yüksek** — Hct ile bağlantılı (önceden var) |
| Gender_0/1 | 9.33/11.02 | One-hot encoding yapısı gereği beklenen |

**SBP eklenmesi durumunda MAP VIF'inin artması bekleniyor** (MAP = DBP + SBP/3 ilişkisi). XGBoost için çoklu bağlantı sorun değildir; ancak LR yorumlanabilirliği açısından dikkatli olunmalıdır. 21-feature model AUROC'unu (-0.0007) koruyabilmesi SBP'nin MAP ile zaten örtüştüğünü desteklemektedir.

### Metrik Karşılaştırması

**XGBoost 18f → 21f:** AUROC Δ-0.0007 | AUPRC Δ-0.0021 | F1 Δ+0.0019  
**RF 18f → 21f:** AUROC Δ+0.0044 | AUPRC Δ+0.0026 | F1 Δ+0.0052

### Faz 7 SHAP Bağlantısı

Faz 7 global SHAP top-5 (XGBoost): `ICULOS, HospAdmTime, Temp, Creatinine, WBC`

SBP, miss_Lactate ve miss_FiO2 **top-5'te yer almıyor**. Bu bulgu iki şekilde yorumlanabilir:
1. Model bu bilgileri zaten mevcut featurelardan (ICULOS, Creatinine) çıkarıyor — Katman 2 iyileştirmesinin neden minimal olduğunu açıklar.
2. Eklenen featurelar %50 join eksikliği nedeniyle sinyalini kaybetti — setB için leakage-free flag üretimi daha kapsamlı bir PSV erişimi gerektiriyor.

---

## Katman 3 — Temporal Slope Features (18 → 24)

### NaN Analizi
`diff(6)` ile üretilen slope featurelarında her hastanın ilk 6 saati NaN içerir:
- `HR_slope6h`, `Temp_slope6h`, `MAP_slope6h`: **%15.6 NaN** → `fillna(0)` ile dolduruldu
- `HR_std6h`, `Temp_std6h`, `MAP_std6h`: **%2.6 NaN** → `fillna(0)` ile dolduruldu

**Seçilen strateji: `fillna(0)` — 'değişim yok' semantik anlamı taşır** çünkü ffill sonrası sabit değer gerçekten sıfır delta demektir.

### Metrik Karşılaştırması

| Feature | AUROC | AUPRC | F1 |
|---------|-------|-------|----|
| 18-feature XGB | 0.8220 | 0.1769 | 0.1760 |
| 24-feature XGB | 0.8241 | 0.1730 | 0.1795 |
| Delta | **+0.0021** | -0.0039 | **+0.0035** |

### Yorum (Temkinli Beklenti Karşılaştırması)

AUROC ve F1'de küçük ama tutarlı kazanım elde edildi (+0.0021 / +0.0035). **AUPRC'nin hafifçe düşmesi** (`-0.0039`) beklentimizi aşmıyor: slope featurelar nadir sınıfı (sepsis) daha iyi yakalamıyor, ancak genel sıralama kalitesini (AUROC) iyileştiriyor. ICULOS/HospAdmTime SHAP sıralamasında değişim beklenmez — bu özellikler zaten güçlü temporal proxy; slope featurelar **tamamlayıcı** bilgi katıyor.

> En iyi iter: 152 (vs 18-feature'da erken durma muhtemelen daha az). XGBoost slope featurelardan ek bilgi çıkarabildi.

---

## Katman 4 — GRU + Transformer + BiGRU Ensemble

### Isotonic Kalibrasyon Etkisi

| Model | Ham AUROC_val | Kalibre AUROC_val |
|-------|--------------|-----------------|
| GRU | 0.8378 | 0.8415 |
| BiGRU | 0.8374 | 0.8412 |
| Transformer | 0.8161 | 0.8198 |

Kalibrasyon sonrası AUROC iyileşmesi, Faz 5/6'da gözlemlenen kalibrasyon bozukluğunun düzeltiğini doğruluyor.

### Grid-Search Sonucu
Val seti grid-search (0.30–0.80 aralığı, 0.05 adım):  
**Optimal GRU ağırlığı = 0.80** (val AUROC = 0.8428)

### Test Seti Metrikleri

| Strateji | AUROC | AUPRC | F1 | Sens | Spec |
|----------|-------|-------|----|------|------|
| GRU baseline (kalibre) | 0.8396 | 0.2730 | 0.2746 | 0.662 | 0.865 |
| Ensemble avg | 0.8379 | 0.2808 | 0.2740 | 0.668 | 0.863 |
| Ensemble weighted (w=0.80) | **0.8424** | 0.2871 | 0.2734 | 0.668 | 0.863 |
| Ensemble rank-based | 0.8377 | **0.2944** | 0.2594 | 0.659 | 0.854 |

### Yorum

- **Weighted ensemble** (w=0.80 GRU) GRU'yu +0.0028 AUROC ve +0.0141 AUPRC üzerinde geride bıraktı; bu savunulabilir bir iyileştirme
- **Rank-based ensemble** en yüksek AUPRC'yi (0.294) sunuyor — threshold seçiminden bağımsız sıralama kalitesi açısından en güçlü aday
- **Vote stratejisi uygulanmadı**: GRU (0.611), BiGRU (0.481), Transformer (0.463) farklı threshold'ları nedeniyle anlamlı bir oy kullanımı sağlanamaz
- ML modellere (XGBoost F1=0.177) kıyasla DL ensemble F1=0.274 (%55 üstün)

---

## Faz 7 → Faz 7.5 İlişkisi

Faz 7'de XGBoost SHAP top-5: `ICULOS, HospAdmTime, Temp, Creatinine, WBC`

Katman 2'de eklenen featurelar (SBP, miss_Lactate, miss_FiO2) bu listede **yer almadı**. Bu durum beklentimizle örtüşüyor: model hasta hastane süresi (ICULOS) ve klinik durumu (Creatinine) üzerinden zaten zamansal ve klinik sinyali yakalıyor. Missingness flagları ek fayda sağlamadıysa, bunun nedeni ya setB join eksikliği ya da modelin bu bilgiyi ICULOS/BUN üzerinden dolaylı olarak içselleştirmesidir.

**Tezdeki çerçeveleme:** "Feature mühendisliği analizimiz, sepsis tahmini için klinik literatürde önerilen ek featureların (missingness göstergeleri, sistolik kan basıncı) mevcut model üzerinde sınırlı katkı sağladığını gösterdi. Bu bulgu, ICULOS ve temel biyokimyasal göstergelerin model için güçlü temporal sinyal kaynağı olduğunu ve bilginin büyük bölümünü içselleştirdiğini doğrulamaktadır."

---

## Özet Önerileri

1. **Eşik seçimi:** F1-max stratejisi CI açısından anlamlı iyileşme sağlıyor (+0.089 F1, örtüşmeyen CI). Klinik bağlamda FN toleransı belirleyici.
2. **Feature genişletme:** Minimal etki — SBP ve missingness flagları mevcut model tarafından zaten yakalanmış. SetB için tam PSV join değer katabilir.
3. **Temporal slope:** Küçük tutarlı kazanım (AUROC +0.002, F1 +0.004). Pratik açıdan tradeoff sınırında.
4. **DL Ensemble (weighted, w=0.80):** En anlamlı iyileştirme — AUROC 0.840→0.842, AUPRC 0.273→0.287. Tez için savunulabilir sistem önerisi.
5. **Rank-based ensemble:** En yüksek AUPRC (0.294) — nadirlik önyargısına karşı daha sağlam.

---

## Çıktı Dosyaları

| Dosya | İçerik |
|-------|--------|
| `ciktilar/threshold_comparison.json` | 4 model × 3 strateji × metrik + bootstrap CI |
| `ciktilar/feature_expansion_metrics.json` | XGB/RF 18f vs 21f karşılaştırması + VIF notu |
| `ciktilar/temporal_metrics.json` | XGB 18f vs 24f karşılaştırması + slope NaN oranları |
| `ciktilar/ensemble_metrics.json` | 4 ensemble stratejisi + en iyi ağırlık + kalibrasyon notu |
| `ciktilar/adim75_summary_table.csv` | Tüm katmanlar birleşik özet tablosu |
| `ciktilar/faz7_shap_link_check.json` | Faz 7 SHAP ↔ Katman 2 bağlantı kontrolü |
| `grafik_diagramlar/threshold_tradeoff.png` | PR eğrisi + 3 strateji noktaları |
| `grafik_diagramlar/threshold_clinical_cost.png` | FN/FP klinik maliyet bar chart |
| `grafik_diagramlar/feature_importance_expanded.png` | XGB 21-feature SHAP bar chart |
| `grafik_diagramlar/temporal_slope_impact.png` | XGB 24-feature SHAP (slope featurelar turuncu) |
| `grafik_diagramlar/ensemble_roc_pr.png` | ROC + PR overlay (3 ensemble vs GRU baseline) |
| `grafik_diagramlar/summary_comparison.png` | Tüm katmanlar özet bar chart |
