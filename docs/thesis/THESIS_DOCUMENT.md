# Yoğun Bakım Hastalarında Sepsis Riskinin

# Makine Öğrenmesi ve Derin Öğrenme Yöntemleriyle Erken Tahmini

## by

## Umut Arslan

## Engineering Project Report

## Mühendislik Proje Raporu

## Yeditepe University

## Faculty of Engineering

## Department of Computer Engineering
## 2026

---

*i*

---

# Yoğun Bakım Hastalarında Sepsis Riskinin

# Makine Öğrenmesi ve Derin Öğrenme Yöntemleriyle Erken Tahmini

## APPROVED BY / ONAYLAYANLAR:

## Doç. Dr. [Danışman Adı Soyadı]................................

## (Supervisor / Danışman)

## Prof. Dr. [Jüri Üyesi Adı Soyadı]................................

## Doç. Dr. [Jüri Üyesi Adı Soyadı]................................

## DATE OF APPROVAL / ONAY TARİHİ: __ / __ / 2026

---

*ii*

---

## ACKNOWLEDGEMENTS

First of all, I would like to thank my advisor [Title and Name] for their guidance and support throughout this project.

I would also like to thank the Yeditepe University Faculty of Engineering, Department of Computer Engineering faculty members who contributed to my education.

Finally, I would like to thank my family and friends for their endless support and encouragement throughout my education.

---

*iii*

---

## ABSTRACT

### Early Prediction of Sepsis Risk in Intensive Care Patients Using Machine Learning and Deep Learning Methods

Sepsis is a leading cause of mortality and morbidity in intensive care units. Early warning systems that produce risk scores from clinical observations and laboratory data can widen the intervention window before sepsis onset. This project develops an early sepsis prediction pipeline on hourly intensive care time-series data derived from the **MIMIC-III Clinical Database**, targeting a predefined prediction horizon (e.g. six hours) rather than instantaneous detection alone.

The proposed system combines classical machine learning models on tabular snapshots and deep learning models on 24-hour sliding windows. Model outputs are made explainable through SHAP, LIME, and temporal attention visualizations, and are exposed via a REST API with a web-based demonstration interface.

On a frozen patient-level test split, the best deep learning model (GRU) achieved **AUROC 0.841** and **AUPRC 0.290**; the best tabular model (XGBoost with hyperparameter optimization) reached **AUROC 0.826** and **AUPRC 0.180** under a sensitivity-at-specificity policy (Spec ≥ 0.85). The results indicate that temporal modeling improves ranking quality in this imbalanced early-warning task, while the deployed prototype supports reproducible evaluation and decision support demonstrations.

**Keywords:** sepsis, early warning, MIMIC-III, machine learning, deep learning, explainable AI

---

*iv*

---

## ÖZET

### Yoğun Bakım Hastalarında Makine Öğrenmesi ve Derin Öğrenme ile Sepsis Riskinin Erken Tahmini

Sepsis, yoğun bakım ünitelerinde önemli mortalite ve morbidite nedenlerinden biridir. Klinik gözlem ve laboratuvar verilerinden üretilen erken uyarı skorları, sepsis başlangıcından önce müdahale penceresini genişletebilir. Bu çalışma, **MIMIC-III Clinical Database** kapsamındaki saatlik yoğun bakım zaman serisi verisi üzerinde, yalnızca anlık tespit değil önceden tanımlı bir tahmin ufku (ör. 6 saat) için sepsis riski tahmin sistemi geliştirmeyi hedefler.

Önerilen sistem; tabular anlık kesitte klasik makine öğrenmesi modelleri ile 24 saatlik kayan pencerede derin öğrenme modellerini birlikte değerlendirir. SHAP, LIME ve zaman ekseni dikkat görselleştirmeleri ile açıklanabilirlik sağlanır; REST API ve web tabanlı demo arayüzü ile sonuçlar sunulur.

Dondurulmuş hasta düzeyinde test bölünmesinde en iyi dizi modeli (GRU) **AUROC 0,841** ve **AUPRC 0,290**; en iyi tabular model (hiperparametre optimizasyonlu XGBoost) **AUROC 0,826** ve **AUPRC 0,180** değerlerine ulaşmıştır (Spesifikite ≥ 0,85 politikası). Sonuçlar, dengesiz erken uyarı görevinde zamansal modellemenin sıralama kalitesini artırdığını; geliştirilen prototipin tekrarlanabilir değerlendirme ve karar destek demosunu desteklediğini göstermektedir.

**Anahtar kelimeler:** sepsis, erken uyarı, MIMIC-III, makine öğrenmesi, derin öğrenme, açıklanabilir yapay zeka

---

*v*

---

## LIST OF SYMBOLS / ABBREVIATIONS

## SEMBOLLER / KISALTMALAR LİSTESİ

| Kısaltma | Açıklama |
|----------|----------|
| AUROC | Receiver Operating Characteristic eğrisi altında kalan alan |
| AUPRC | Precision–Recall eğrisi altında kalan alan |
| YBÜ | Yoğun bakım ünitesi |
| ML | Makine öğrenmesi (Machine Learning) |
| DL | Derin öğrenme (Deep Learning) |
| XAI | Açıklanabilir yapay zeka (Explainable AI) |
| REST | Representational State Transfer (HTTP tabanlı servis mimarisi) |
| API | Application Programming Interface |
| SHAP | SHapley Additive exPlanations |
| LIME | Local Interpretable Model-agnostic Explanations |
| GRU | Gated Recurrent Unit |
| LSTM | Long Short-Term Memory |
| h | Tahmin ufku (saat) |

---

## ŞEKİLLER LİSTESİ

| Şekil | Başlık | Bölüm |
|-------|--------|-------|
| Figure 4.1 | Genel sistem mimarisi | §4.2.1 |
| Figure 4.2 | Proje iş akış şeması | §4.2.3 |
| Figure 5.1 | Ham veride eksik değer oranları | §5.1.2 |
| Figure 5.2 | HorizonLabel / sınıf dengesi | §5.1.2 |
| Figure 5.3 | Hasta düzeyinde train/val/test bölünmesi | §5.1.4 |
| Figure 5.4 | Ön işleme boru hattı akışı | §5.1.4 |
| Figure 5.5 | Tabular model özellik önemi (XGB/RF) | §5.2.1 |
| Figure 5.6 | XGBoost hiperparametre ısı haritası | §5.2.2 |
| Figure 5.7 | Tahmin ufku (h) karşılaştırması | §5.2.3 |
| Figure 5.8 | Derin öğrenme model metrik karşılaştırması | §5.3.1 |
| Figure 5.9 | BiGRU dikkat ısı haritası (eğitim) | §5.3.1 |
| Figure 5.10 | Temporal Transformer eğitim eğrileri | §5.3.2 |
| Figure 5.11 | LIME yerel açıklama örneği | §5.4 |
| Figure 5.12 | Demo uygulama akış şeması | §5.5.2 |
| Figure 6.1 | Optuna: baseline vs iyileştirilmiş XGB/RF (h=6) | §6.3 |
| Figure 6.2 | ML ROC eğrileri (beş model) | §6.3 |
| Figure 6.3 | ML PR eğrileri | §6.3 |
| Figure 6.4 | ML lead-time dağılımları | §6.3 |
| Figure 6.5 | ML karmaşıklık matrisleri | §6.3 |
| Figure 6.6 | ML ve DL ROC eğrileri (üst üste) | §6.5 |
| Figure 6.7 | ML ve DL PR eğrileri (üst üste) | §6.5 |
| Figure 6.8 | Temporal Transformer karmaşıklık matrisi | §6.5 |
| Figure 6.9 | SHAP global özeti (XGBoost) | §6.6 |
| Figure 6.10 | BiGRU zaman ekseni dikkati (24 saat) | §6.6 |
| Figure 6.11 | Transformer zaman ekseni dikkati | §6.6 |
| Figure 6.12 | DL ensemble ROC/PR | §6.7 |
| Figure 6.13 | Eşik analizi — klinik maliyet | §6.7 |
| Figure 6.14 | Gelişmiş analiz özet karşılaştırması | §6.7 |

*Ek tier (quick/standard/thorough) eğitim eğrileri ve alternatif grafikler: bkz. [Ek E — Ek figürler katalog](#e-ek-figürler-katalog).*

---

*vi*


## İçindekiler

**Ön bölümler**

- [Onay Sayfası](#approved-by--onaylayanlar)
- [ACKNOWLEDGEMENTS / TEŞEKKÜR](#acknowledgements)
- [ABSTRACT](#abstract)
- [ÖZET](#özet)
- [ŞEKİLLER LİSTESİ](#şekiller-listesi)
- TABLOLAR LİSTESİ
- SEMBOLLER / KISALTMALAR LİSTESİ

**Ana bölümler**

1. [Giriş](#1-giriş)
   - 1.1. [Problem Tanımı](#11-problem-tanımı)
   - 1.2. [Gereksinimler](#12-gereksinimler)
2. [Arka Plan (Background)](#2-arka-plan-background)
   - 2.1. [Klasik ML Yaklaşımları](#21-klasik-ml-yaklaşımları)
   - 2.2. [Derin Öğrenme Yaklaşımları](#22-derin-öğrenme-yaklaşımları)
   - 2.3. [Sınıf Dengesizliği ve Hedef Tanımı](#23-sınıf-dengesizliği-ve-hedef-tanımı)
   - 2.4. [Metodoloji Karşılaştırması](#24-metodoloji-karşılaştırması-sepsis-early-detection)
3. [Metodoloji (Methodology)](#3-metodoloji-methodology)
   - 3.1. [Sepsis Tahmin Yaklaşımları](#31-sepsis-tahmin-yaklaşımları)
   - 3.2. [Kütüphaneler ve Çerçeveler](#32-kütüphaneler-ve-çerçeveler)
   - 3.3. [Makine Öğrenmesi Çerçeveleri](#33-makine-öğrenmesi-çerçeveleri)
   - 3.4. [Performans Metrikleri](#34-performans-metrikleri)
4. [Analiz ve Tasarım (Analysis & Design)](#4-analiz-ve-tasarım-analysis--design)
   - 4.1. [Analiz](#41-analiz)
     - 4.1.1. [Fonksiyonel Gereksinimler](#411-fonksiyonel-gereksinimler)
     - 4.1.2. [Fonksiyonel Olmayan Gereksinimler](#412-fonksiyonel-olmayan-gereksinimler)
   - 4.2. [Tasarım](#42-tasarım)
     - 4.2.1. [Mimari Tasarım](#421-mimari-tasarım)
     - 4.2.2. [Kullanım Durumları ve Paydaşlar](#422-kullanım-durumları-ve-paydaşlar)
     - 4.2.3. [Veri Akış Diyagramı](#423-veri-akış-diyagramı)
     - 4.2.4. [Sıra Diyagramı](#424-sıra-diyagramı)
     - 4.2.5. [Sınıf Diyagramı](#425-sınıf-diyagramı)
     - 4.2.6. [Durum Diyagramı](#426-durum-diyagramı)
   - 4.3. [Model Seçimi](#43-model-seçimi)
     - 4.3.1. [Tabular ve Dizi Model Ayrımı](#431-tabular-ve-dizi-model-ayrımı)
     - 4.3.2. [Ufuk Etiketi ve Pencere Tasarımı](#432-ufuk-etiketi-ve-pencere-tasarımı)
5. [Uygulama (Implementation)](#5-uygulama-implementation)
   - 5.1. [Veri Seti ve Ön İşleme](#51-veri-seti-ve-ön-işleme)
     - 5.1.1. [Veri Seti](#511-veri-seti)
     - 5.1.2. [Veri Keşif ve Temizleme](#512-veri-keşif-ve-temizleme)
     - 5.1.3. [Öznitelik Mühendisliği ve Ölçekleme](#513-öznitelik-mühendisliği-ve-ölçekleme)
     - 5.1.4. [Bölünme ve Pencere Üretimi](#514-bölünme-ve-pencere-üretimi)
   - 5.2. [Klasik Makine Öğrenmesi Modelleri](#52-klasik-makine-öğrenmesi-modelleri)
     - 5.2.1. [Model Oluşturma ve Eğitim](#521-model-oluşturma-ve-eğitim)
     - 5.2.2. [Hiperparametre Optimizasyonu](#522-hiperparametre-optimizasyonu)
     - 5.2.3. [Tahmin Ufku Genişletmesi](#523-tahmin-ufku-genişletmesi)
   - 5.3. [Derin Öğrenme Modelleri](#53-derin-öğrenme-modelleri)
     - 5.3.1. [Tekrarlayan Modeller](#531-tekrarlayan-modeller)
     - 5.3.2. [Temporal Transformer](#532-temporal-transformer)
   - 5.4. [Açıklanabilirlik Uygulaması](#54-açıklanabilirlik-uygulaması)
   - 5.5. [REST API ve Demo Uygulaması](#55-rest-api-ve-demo-uygulaması)
     - 5.5.1. [Arka Uç (FastAPI)](#551-arka-uç-fastapi)
     - 5.5.2. [Ön Yüz ve Çalışma Zamanı Mimarisi](#552-ön-yüz-ve-çalışma-zamanı-mimarisi)
   - 5.6. [Paralel Duyarlılık Deneyi](#56-paralel-duyarlılık-deneyi)
6. [Test ve Değerlendirme (Testing & Evaluation)](#6-test-ve-değerlendirme-testing--evaluation)
   - 6.1. [Gereksinim–Kanıt Özeti](#61-gereksinimkanıt-özeti)
   - 6.2. [Birim ve Uçtan Uca Testler](#62-birim-ve-uçtan-uca-testler)
   - 6.3. [Makine Öğrenmesi Sonuçları](#63-makine-öğrenmesi-sonuçları)
   - 6.4. [Derin Öğrenme Sonuçları](#64-derin-öğrenme-sonuçları)
   - 6.5. [ML ve DL Karşılaştırması](#65-ml-ve-dl-karşılaştırması)
   - 6.6. [Model Açıklanabilirliği (XAI)](#66-model-açıklanabilirliği-xai)
   - 6.7. [Gelişmiş Analizler](#67-gelişmiş-analizler)
7. [Sonuç (Conclusion)](#7-sonuç-conclusion)
   - 7.1. [Özet Başarı Tablosu](#71-özet-başarı-tablosu)
   - 7.2. [Sınırlılıklar](#72-sınırlılıklar)
   - 7.3. [Gelecek Çalışmalar](#73-gelecek-çalışmalar)
   - 7.4. [Teknik Katkılar](#74-teknik-katkılar)

[Kaynakça](#kaynakça) · [Ekler](#ekler)

---

## 1. Giriş

### 1.1 Problem Tanımı

Yoğun bakım ünitelerinde (YBÜ) sepsis mortalite ve morbiditenin önemli nedenlerinden biridir. Erken uyarı sistemleri, klinik gözlem ve laboratuvar akışına ek olarak risk skorları üreterek müdahale penceresini genişletebilir. Bu proje, **MIMIC-III Clinical Database** kapsamındaki yoğun bakım zaman serisi verisi üzerinden **gelecek ufku** içinde sepsis gelişimini tahmin etmeyi ve üretilen kararların **açıklanabilir** olmasını hedefler.

**Çözülen problem:** Saatlik hasta gözlemleri ve demografik özniteliklerden yola çıkarak, önceden tanımlı bir **ufuk** (ör. 6 saat) içinde sepsis başlangıcı gelişip gelişmeyeceğini ikili sınıflandırma olarak tahmin etmek.

**Bağlam:** Veri, çoklu merkez yoğun bakım kayıtlarından türetilmiş ham gözlem akışlarıdır; hasta kimlikleri anonimleştirilmiştir. Tahmin bir **anlık kesit** (tabular snapshot) veya **son W saatlik pencere** (derin öğrenme) üzerinden yapılabilir. Model çıktıları doğrudan tanı yerine **destek karar** amaçlıdır; prospektif klinik doğrulama bu çalışmanın kapsamı dışındadır.

Motivasyon üç başlıkta toplanır: (i) dengesiz sınıflar altında anlamlı **AUPRC** ve klinik olarak bağlanabilir **duyarlılık / özgüllük** dengesi; (ii) tabular ve dizisel (pencereli) modellerin birlikte değerlendirilmesi; (iii) araştırma prototipinin REST tabanlı bir **demo** ile son kullanıcıya yaklaştırılması.

### 1.2 Gereksinimler

Önerilen çözüm, yoğun bakım hastalarının saatlik klinik gözlemlerinden yola çıkarak belirli bir zaman ufku içinde sepsis gelişim riskini makine öğrenmesi ve derin öğrenme modelleriyle tahmin etmeyi; üretilen skorları ise açıklanabilir bir demo ortamı üzerinden sunmayı hedefler. Bu nedenle proje gereksinimleri büyük ölçüde seçilen modellerin yeteneklerine, veri ön işleme protokolüne ve REST API ile web tabanlı ön yüzün davranışına bağlıdır.

Fonksiyonel açıdan sistem, hem anlık kesit (tabular) hem de son 24 saatlik kayan pencere üzerinden ikili sınıflandırma yapabilmelidir. Tabular tarafta en az beş klasik model (logistik regresyon, rastgele orman, XGBoost, gradyan artırma, Gaussian Naive Bayes) ile olasılık skoru üretilmelidir. Dizi tarafta GRU, LSTM, BiGRU+Attention ve temporal transformer mimarileri kullanılmalıdır. Tüm modeller hasta düzeyinde sabit eğitim, doğrulama ve test bölünmesi altında değerlendirilmelidir. Klinik karar desteğine uygun olarak tabular modeller için SHAP tabanlı global önem, yerel açıklama için LIME ve dizi modeller için zaman ekseni dikkat görselleştirmeleri sunulmalıdır. Tahmin ve meta veri servisleri HTTP üzerinden erişilebilir olmalı; demo arayüzünde snapshot ve pencereli tahmin akışları gösterilebilmelidir.

Fonksiyonel olmayan gereksinimler bilimsel geçerliliği ve tekrarlanabilirliği güvence altına alır. Öznitelik ölçekleyicisi yalnızca eğitim verisine oturtularak veri sızıntısı engellenmeli; hasta bazlı bölünme manifesti (`splits.json`) dondurulmuş biçimde tüm deneylerde tekrar kullanılmalıdır. REST API otomatik birim testler (`pytest`) ve uçtan uca duman testleri ile korunmalı; kod, model ve rapor çıktıları faz klasörlerinde (`adim_*`) izlenebilir tutulmalıdır. Proje Python 3.x ortamında geliştirilmiş olup ön işleme ve klasik ML için scikit-learn, tabular güçlendirme için XGBoost, dizi modelleri için PyTorch, sunum katmanı için FastAPI ve Next.js kullanılmaktadır. CPU zorunludur; GPU eğitim süresini kısaltmak için isteğe bağlıdır ve sistem CPU ile de çalışacak şekilde ölçeklendirilmiştir.

Erken sepsis uyarısında tahmin doğruluğu temel bir test gereksinimidir. İkili sınıflandırma performansı **AUROC** ve dengesiz sınıflar altında **AUPRC** ile ölçülür; klinik politika gereği **Sens@Spec=0.85**, **F1** ve **lead-time** dağılımları raporlanır. Bu metrikler dondurulmuş test kümesinde doğrulanır; açıklanabilirlik SHAP, LIME ve attention çıktılarıyla, servis katmanı ise **28** birim test ve **13** uçtan uca HTTP kontrolü (`verify_pipeline_e2e.py`) ile kanıtlanır. Ayrıntılı gereksinim–kanıt eşlemesi [§6.1](#61-gereksinimkanıt-özeti) altında verilir.

---

## 2. Arka Plan (Background)

Bu bölüm, yoğun bakım ortamında erken sepsis tahminine yönelik literatürü özetler. **MIMIC-III** ver tabanı ve türev yoğun bakım kohortları üzerinde yürütülen klasik makine öğrenmesi ve derin öğrenme çalışmaları, sınıf dengesizliği sorunu ve farklı hedef tanımları (anlık tespit ile ufuklu erken uyarı) karşılaştırılarak ele alınır; böylece bu tezde izlenen yöntemsel tercihlerin bağlamı kurulur.

### 2.1 Klasik ML yaklaşımları

MIMIC-III ve benzeri yoğun bakım veri tabanları üzerinde tabular makine öğrenmesi ile erken sepsis tahmini yaygın biçimde incelenmiştir. Reyna ve ark. [2], klinik tablo verisiyle erken sepsis tahmininde XGBoost dahil birçok modeli değerlendirmiş; en iyi takımlar validation koşulunda **AUROC ≈ 0,80** düzeyinde performans bildirmiştir. Zhao ve ark. [6], MIMIC-III ICU kayıtları üzerinde makine öğrenmesi tabanlı erken sepsis tahmin modeli geliştirmiştir. Moor ve ark. [4] ile Islam ve ark. [7] sistematik derlemelerinde, çalışmaların büyük çoğunluğunun MIMIC-II/MIMIC-III türevi kohortları kullandığı; AUROC değerlerinin protokole göre **0,80–0,97** aralığında seyrettiği; ancak sepsis tanımı, tahmin penceresi ve değerlendirme setinin heterojen olduğu vurgulanmıştır.

| Çalışma | Veri kaynağı / yöntem | AUROC | Not |
|---------|------------------------|-------|-----|
| Reyna et al. (2020) [2] | Tabular ML (XGBoost) | 0,80 | Validation; anlık/erken tahmin protokolü |
| Zhao et al. (2021) [6] | MIMIC-III; ML algoritmaları | — | Erken sepsis tahmini; bkz. [6] |
| Bu çalışma (ML) | MIMIC-III; XGBoost, h=6 | **0,822** | Test; frozen split |
| Bu çalışma (ML) | MIMIC-III; XGBoost + Optuna, h=6 | **0,826** | Test; frozen split |

*Not: Doğrudan kıyas için protokol (ufuk, split, eşik) uyumu gerekir; bu çalışmada ana hedef **6 saatlik ufuk** ve **Spec≥0,85** politikasıdır.*

### 2.2 Derin öğrenme yaklaşımları

Zaman serisi yapısını modellemek için tekrarlayan mimariler ve dikkat tabanlı derin modeller literatürde sık kullanılmaktadır. Moor ve ark. [3], çok merkezli ICU kohortlarında self-attention tabanlı derin öğrenme ile sepsis tahmininde site-içi doğrulamada **AUROC 0,846** (95% CI: 0,841–0,852), siteler arası dış doğrulamada **AUROC 0,761** bildirmiştir. Goh ve ark. [5], yapılandırılmış veri ile klinik metin notlarını birleştiren SERA algoritması ile sepsis başlangıcından **12 saat önce AUROC 0,94** (duyarlılık/özgüllük 0,87) raporlamıştır. Yan ve ark. [8], yapılandırılmış veriye klinik metin eklenmesinin sepsis tahminini iyileştirdiğini sistematik olarak özetlemiştir.

| Çalışma | Mimari / veri | AUROC | Not |
|---------|---------------|-------|-----|
| Moor et al. (2023) [3] | Derin öğrenme + self-attention; çok merkez | 0,846 (iç) / 0,761 (dış) | Sepsis-3; saatlik ICU verisi |
| Goh et al. (2021) [5] | SERA (tabular + klinik metin) | 0,94 | 12 saat önce |
| Bu çalışma (DL) | GRU; 24 saat pencere, MIMIC-III | **0,841** | Test; frozen split |

Bu çalışmada **GRU** tabanlı dizi modeli en yüksek **AUPRC (0,290)** değerini vermiştir ([§6.4](#64-derin-öğrenme-sonuçları)).

### 2.3 Sınıf dengesizliği ve hedef tanımı

Hasta düzeyinde sepsis prevalansı yaklaşık **%7,27** iken, ufuklu ikili hedef (**HorizonLabel**, örn. 6 saat) pozitif oranı yaklaşık **%2,71** civarındadır (bu çalışma, Faz 3 ön işleme). Bu ayrım, yüksek AUROC ile düşük mutlak F1’in birlikte görülebileceğini açıklar; gelişmiş analizlerde eşik seçimi ve ensemble ile denge aranmıştır. Moor ve ark. [4] ile Islam ve ark. [7], dengesiz sınıflar altında yalnızca AUROC yerine **AUPRC** raporlamasının önemini vurgulamaktadır.

**AUPRC yorumu:** İkili sınıflandırmada rastgele bir sınıflandırıcının AUPRC’si pozitif sınıf oranına yaklaşır (bizde test kümesinde **≈0.027**). XGBoost AUPRC **0.180** değeri, rastgele taban çizgisinin yaklaşık **6–7 kat** üzerindedir; mutlak değer düşük görünse de dengesiz veride beklenen bir profildir. Anlık tespit (h=0) ve validation seti üzerinde raporlanan referans çalışmalardaki yüksek AUPRC (ör. **0.65**) doğrudan kıyaslanmamalıdır — görev tanımı, değerlendirme seti ve metodoloji farklıdır ([§6.3.1](#631-auprc-neden-düşük-görünüyor)).

### 2.4 Metodoloji karşılaştırması (sepsis-early-detection)

Referans olarak incelenen **sepsis-early-detection** çalışması anlık sepsis tespiti (`SepsisLabel`, h=0) üzerine kuruludur ve validation setinde XGBoost için **AUROC ≈ 0.958** bildirmektedir. Bu çalışma ile karşılaştırma Faz 4.5 ve Faz 4.6’da sistematik yapılmıştır.

| Boyut | sepsis-early-detection | Bu çalışma (sepsis-son) |
|-------|------------------------|-------------------------|
| Hedef | Anlık sepsis (h=0) | **6 saat ileri ufuk (h=6)** |
| Özellik | ~22+ (Hour, Unit, ID dahil olabilir) | **18** (sızıntı riski düşük) |
| Split | Hasta bazlı dış bölünme | Hasta bazlı **frozen** split |
| Denge | SMOTEENN 1:1 | `scale_pos_weight` / `class_weight` |
| HPO | Optuna (F1, satır CV) | Optuna (**val AUROC**, hasta ayrı val) |
| Rapor | Validation, eşik 0.5 | **Test**, Spec≥0.85 eşiği |

**Alınan teknikler (Faz 4.6):** Optuna ile XGB/RF hiperparametre araması; `metadata.json` versiyonlama.

**Bilinçli olarak alınmayanlar:** SMOTEENN 1:1 (hasta-bazlı split ile yapay metrik şişmesi); anlık tespit hedefi; `Patient_ID`/`Hour` özellik olarak; satır-bazlı çapraz doğrulama.

**Not (paralel kol):** Ana çizgide **`scale_pos_weight` / `class_weight`** kullanılmıştır; **SMOTE** kullanılmaz. Raporlanan paralel deneyde (`adim_10_2026-05-23/rapor.md`) **SMOTETomek + v2 ön işlem** ile duyarlılık taranmış olup ana protokolle birebir aynı değildir; kanonik iyileştirmeler Optuna hiperparametre araması ve dondurulmuş split üzerinden sunulmuştur.

Aynı Optuna tekniği h=6 protokolünde test AUROC’u XGBoost için **0.822 → 0.826**, Random Forest için **0.798 → 0.815** düzeyine taşımıştır (`adim_4_6_2026-05-20/rapor.md`). early-detection ile kalan AUROC farkı (~0.13) esas olarak **görev tanımı ve özellik seti** farkından kaynaklanır; erken teşhis senaryosunda bu fark kabul edilebilir bir metodolojik tercihtir.

---

## 3. Metodoloji (Methodology)

Bu bölüm, erken sepsis tahmininde izlenen yöntemsel çerçeveyi, kullanılan yazılım bileşenlerini ve değerlendirme metriklerini özetler. Uygulama ayrıntıları [§5](#5-uygulama-implementation) altında verilir.

### 3.1 Sepsis Tahmin Yaklaşımları

Çalışmada iki tamamlayıcı tahmin hattı birlikte değerlendirilmiştir:

- **Tabular (anlık kesit):** Her saat dilimindeki 18 klinik öznitelikten ikili sınıflandırma; beş klasik ML modeli ile olasılık skoru.
- **Dizi (pencereli):** Son **W=24** saatlik gözlem penceresi üzerinden zamansal bağımlılık; GRU, LSTM, BiGRU+Attention ve temporal transformer mimarileri.

Hedef değişken **HorizonLabel** ile tanımlanır: verilen anda sonraki **h** saat içinde sepsis başlangıcı gelişecekse pozitif, aksi halde negatif. Ana protokol **h=6** saatlik erken uyarı ufku üzerine kuruludur; **h=0** (anlık) ve **h=24** ufukları karşılaştırmalı analiz için eklenmiştir.

Sınıf dengesizliği **`scale_pos_weight`** / **`class_weight`** ile ele alınmış; hasta bazlı **dondurulmuş split** ile veri sızıntısı önlenmiştir.

### 3.2 Kütüphaneler ve Çerçeveler

| Bileşen | Rol |
|---------|-----|
| **Python** | Ön işleme, eğitim, backend iş mantığı |
| **pandas / NumPy** | Tablo işlemleri ve tensör öncesi diziler |
| **scikit-learn** | Klasik ML modelleri ve ölçekleyici |
| **XGBoost** | Gradyan artırımlı ağaç tabanlı güçlü tabular model |
| **PyTorch** | Dizi modellerinin eğitimi ve çıkarımı |
| **FastAPI** | REST API ve OpenAPI şeması |
| **Next.js (React)** | Demo ön yüzü (`/simulator`, `/aciklanabilirlik`) |
| **SHAP / LIME** | Global ve yerel açıklanabilirlik |

### 3.3 Makine Öğrenmesi Çerçeveleri

**Klasik ML:** Logistik regresyon, rastgele orman, XGBoost, gradyan artırma ve Gaussian Naive Bayes; hiperparametre araması için **Optuna** (validation AUROC hedefli).

**Derin öğrenme:** PyTorch tabanlı tekrarlayan ağlar (LSTM, GRU, BiGRU+Attention) ve CLS tabanlı temporal transformer; eğitim maliyetine göre quick / standard / thorough katmanları.

**Açıklanabilirlik:** Tabular modellerde SHAP (global) ve LIME (yerel); dizi modellerde softmax dikkat ağırlıkları.

### 3.4 Performans Metrikleri

| Metrik | Açıklama |
|--------|----------|
| **AUROC** | ROC eğrisi altında kalan alan; genel ayırt etme gücü |
| **AUPRC** | Precision–recall eğrisi altında alan; dengesiz sınıflarda birincil metrik |
| **Sens@Spec=0.85** | Spesifikite ≥ %85 iken duyarlılık; klinik alarm politikası |
| **F1** | Precision ve recall harmonik ortalaması |
| **Lead-time** | İlk doğru pozitif alarm ile sepsis başlangıcı arasındaki süre (saat) |
| **Brier** | Olasılık kalibrasyonu (tabular modeller) |

Tüm modeller **dondurulmuş test kümesinde** raporlanır; prospektif klinik doğrulama kapsam dışındadır.

---

## 4. Analiz ve Tasarım (Analysis & Design)

Bu bölüm **işletim sistemi, programlama dili ve üçüncü parti kütüphane adlarından bağımsız** olarak yazılmıştır; farklı platform ekiplerine dağıtılabilir bir mimari analiz sunar. Gerçek bileşen adları [§5](#5-uygulama-implementation) altında verilir.

### 4.1 Analiz

#### 4.1.1 Fonksiyonel Gereksinimler

| Kimlik | Gereksinim |
|--------|------------|
| FR-1 | Tabular kesitte en az beş klasik ML modeli ile olasılık skoru üretimi |
| FR-2 | 24 saatlik pencerede en az dört dizi modeli ile skor üretimi |
| FR-3 | Sabit hasta düzeyinde eğitim / doğrulama / test bölünmesi ile raporlanabilir metrikler |
| FR-4 | Global önem (tabular), yerel örnek açıklaması ve zaman ekseni dikkat görselleştirmesi |
| FR-5 | HTTP üzerinden tahmin ve meta veri servisleri; demo arayüzünde snapshot ve pencereli tahmin |

#### 4.1.2 Fonksiyonel Olmayan Gereksinimler

| Kimlik | Gereksinim |
|--------|------------|
| NFR-1 | Öznitelik ölçekleyicisinin yalnızca eğitim verisine oturtulması |
| NFR-2 | Bölünme manifestinin dondurulması (`frozen`) ve tüm deneylerde tekrar kullanımı |
| NFR-3 | API için otomatik birim test ve uçtan uca duman testleri |
| NFR-4 | Proje çıktılarının faz bazlı klasörlerde (`adim_*`) izlenebilir olması |

### 4.2 Tasarım

#### 4.2.1 Mimari Tasarım

#### Figure 4.1. Genel sistem mimarisi

![Figure 4.1. Genel sistem mimarisi](figures/adim_1_2026-05-07/mimari_genel.png)

#### 4.2.2 Kullanım Durumları ve Paydaşlar

- **Klinisyen / demosu kullanan kullanıcı:** Anlık hasta özniteliklerini girer veya ön tanımlı profillerden seçer; risk skoru ve açıklama özetini okur.
- **Veri mühendisi:** Ham gözlem akışını işlenmiş tablo ve tensör formatına dönüştürür; bölünme manifestini üretir.
- **Model mühendisi:** Tabular ve dizi modellerini eğitir; metrikleri sabit test kümesinde raporlar.
- **Sistem entegratörü:** Tahmin ve meta veri uçlarını uygulama ön yüzüne bağlar.

#### 4.2.3 Veri Akış Diyagramı

#### Figure 4.2. Proje iş akış şeması

![Figure 4.2. Proje iş akış şeması](figures/adim_1_2026-05-07/tez_akis_semasi.png)

*Kaynak: Faz 1 planlama çıktısı — veri hazırlığından demo teslimine kadar faz sırası.*

```mermaid
flowchart LR
  subgraph ingest [VeriAlimi]
    Raw[HamSaatlikGozlemler]
  end
  subgraph prep [OnIsleme]
    Clean[TemizleVeDoldur]
    Split[HastaBazliBolme]
    Feat[OlcekleVeKodla]
    Win[PencereUret]
  end
  subgraph train [Egitim]
    MLTrain[TabularModeller]
    DLTrain[DiziModeller]
  end
  subgraph serve [Servis]
    API[TahminServisi]
    XAI[AciklamaServisi]
  end
  subgraph ui [Arayuz]
    Demo[DemoPaneli]
  end
  Raw --> Clean --> Split --> Feat
  Feat --> MLTrain
  Feat --> Win --> DLTrain
  MLTrain --> API
  DLTrain --> API
  MLTrain --> XAI
  DLTrain --> XAI
  API --> Demo
  XAI --> Demo
```

#### 4.2.4 Sıra Diyagramı

```mermaid
sequenceDiagram
  participant U as Kullanici
  participant F as DemoArayuzu
  participant A as TahminServisi
  participant M as ModelKatmani
  participant X as AciklamaKatmani
  U->>F: Snapshot veya preset seçimi
  F->>A: Tahmin isteği
  A->>M: Skor hesaplama
  M-->>A: Olasılıklar
  A-->>F: Yanıt gövdesi
  F->>U: Kartlar ve uyarılar
  opt Aciklama talebi
    F->>A: Açıklama isteği
    A->>X: Önem veya yerel çökme
    X-->>F: Top-K öznitelik katkıları
  end
```

#### 4.2.5 Sınıf Diyagramı

```mermaid
classDiagram
  class OnIslemeModulu {
    +hamAkisiYukle()
    +eksikDegerIsle()
    +bolmeManifestiUret()
    +olcekleyiciEgit()
  }
  class TabularModelHavuzu {
    +egit()
    +olasilik(): Float
  }
  class DiziModelHavuzu {
    +egit()
    +olasilik(): Float
    +zamanAgirliklari(): Vector
  }
  class AciklamaServisi {
    +globalOnem()
    +yerelOrnek()
    +zamanHaritasi()
  }
  class TahminUçNoktasi {
    +tabularTahmin()
    +diziTahmin()
  }
  OnIslemeModulu --> TabularModelHavuzu
  OnIslemeModulu --> DiziModelHavuzu
  TahminUçNoktasi --> TabularModelHavuzu
  TahminUçNoktasi --> DiziModelHavuzu
  TahminUçNoktasi --> AciklamaServisi
```

#### 4.2.6 Durum Diyagramı

```mermaid
stateDiagram-v2
  [*] --> Izleme
  Izleme --> YuksekRisk: skor_esik_ustu
  YuksekRisk --> Izleme: kullanici_sifirlama
```

**Kalıcı veri — kavramsal varlıklar:** İlişkisel bir üretim veritabanı kullanılmamıştır; sistem **dosya tabanlı çıktılar** ile çalışır.

```mermaid
erDiagram
  HASTA ||--o{ GOZLEM_SATIRI : zamanIcinde
  BOLUM_MANIFESTI ||--|{ HASTA : trainValTestAtamasi
  ISLENMIS_TABLO ||--o{ GOZLEM_SATIRI : turetilmis
  PENCERE_TENSORU ||--|{ HASTA : egitimAltKumesi
  MODEL_AGIRLIK ||--|| EGITIM_KOSULU : sabitSplitAltinda
```

### 4.3 Model Seçimi

#### 4.3.1 Tabular ve Dizi Model Ayrımı

Tabular modeller anlık klinik tablo üzerinden hızlı çıkarım sağlar; dizi modeller 24 saatlik temporal bağlamı yakalar. Her iki aile de aynı 18 öznitelik setini kullanır; karşılaştırma dondurulmuş test kümesinde yapılır.

#### 4.3.2 Ufuk Etiketi ve Pencere Tasarımı

```
PROSEDÜR EtiketUfkundaSepsis(zamanSerisi, ufukSaat):
  her t anı için:
    eğer aralık (t, t + ufukSaat] içinde sepsisBaşlangıcı varsa:
      hedef[t] ← Pozitif
    aksi halde:
      hedef[t] ← Negatif

PROSEDÜR PencereOlustur(zamanSerisi, W, adım):
  çıktı ← boş liste
  hasta başına:
    uzunluk ≥ W ise kayan pencereler üret (adım ile)
    aksi halde tek pencere için sıfır-dolgu uygula (tanımlı eşik altı istasyonları hariç tut)
  döndür çıktı tensörü ve maske
```

---

## 5. Uygulama (Implementation)

Bu bölümde veri boru hattı, model eğitimi, açıklanabilirlik, REST API ve demo uygulamasının uygulama ayrıntıları verilir. Tasarım özeti [§4](#4-analiz-ve-tasarım-analysis--design) altındadır. İç geliştirme fazları (`adim_*`) konu bazlı alt bölümlere dağıtılmıştır.

### 5.1 Veri Seti ve Ön İşleme

> **Kaynak:** `adim_2_2026-05-07/`, `adim_3_2026-05-07/`

#### 5.1.1 Veri Seti

- **Kaynak:** **MIMIC-III Clinical Database**; yoğun bakım ünitelerinden türetilmiş saatlik hasta gözlemleri.
- **Özet istatistik:** ~40.336 hasta; ham ~1.55M satır; train / doğrulama / test hasta sayıları **28.234 / 6.051 / 6.051** [Faz 3 raporu].
- **Sepsis oranı (hasta düzeyi):** ~**%7.27** (her bölümde tutarlı stratifikasyon).
- **HorizonLabel pozitif oranı:** ~**%2.71** (6 saatlik ufuk).

**Öznitelik seti (18 feature)**

| Grup | Öznitelikler |
|------|-------------|
| Vital bulgular | HR, O2Sat, Temp, MAP, Resp |
| Laboratuvar | BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets |
| Demografik / süre | Age, HospAdmTime, ICULOS |
| Cinsiyet (one-hot) | Gender_0, Gender_1 |

#### 5.1.2 Veri Keşif ve Temizleme

EDA ile çok sayıda öznitelikte **>%80 ham eksiklik** tespit edildi; eleme kararı, kanıtlanmış sütun listesi ile uyumlu tutuldu. Sekiz adımlı boru hattının ilk aşamaları: birleştirme, yüksek eksiklikli sütun elemesi, hasta içi ileri/geri doldurma. pandas 2.x uyumu için grup içi doldurma `transform` ile yapıldı.

#### Figure 5.1. Ham veride eksik değer oranları

![Figure 5.1. Ham veride eksik değer oranları](figures/adim_2_2026-05-07/missing_bar.png)

#### Figure 5.2. HorizonLabel / sınıf dengesi

![Figure 5.2. HorizonLabel / sınıf dengesi](figures/adim_2_2026-05-07/label_balance.png)

*Ek EDA grafikleri (vital/lab kutu grafikleri, eksiklik ısı haritası, dizi uzunluğu): bkz. [Ek E — Ek figürler katalog](#e-ek-figürler-katalog).*

#### 5.1.3 Öznitelik Mühendisliği ve Ölçekleme

Seçili laboratuvar alanlarında log dönüşümü uygulandı; ölçekleyici **yalnızca eğitim** kümesinde oturtuldu; cinsiyet one-hot kodlandı.

#### 5.1.4 Bölünme ve Pencere Üretimi

Hasta bazlı `splits.json` **frozen** olarak tüm deneyler boyunca sabitlendi. Ufuk etiketi (**HorizonLabel**) ve **W=24 / stride=6** ile kayan pencere üretildi (`windows_train.npz`: **94.535 × 24 × 18**).

#### Figure 5.3. Hasta düzeyinde train/val/test bölünmesi

![Figure 5.3. Hasta düzeyinde train/val/test bölünmesi](figures/adim_3_2026-05-07/train_val_test_split.png)

#### Figure 5.4. Ön işleme boru hattı akışı

![Figure 5.4. Ön işleme boru hattı akışı](figures/adim_3_2026-05-07/pipeline_flow.png)


### 5.2 Klasik Makine Öğrenmesi Modelleri

> **Kaynak:** `adim_4_2026-05-07/rapor.md`, `adim_4_6_2026-05-20/rapor.md`, `adim_4_7_2026-05-23/rapor.md`

#### 5.2.1 Model Oluşturma ve Eğitim

`train_5_models.py` ile beş tabular model eğitildi; Spesifite≈0.85 politika eşiğinde raporlandı. XGBoost için hiperparametre ızgarası ve `scale_pos_weight`; diğer modellerde sınıf ağırlıkları kullanıldı. `snapshot_thresholds.json` ile sabit eşikler backend’e bağlandı. Anlık kesit çıkarımı REST üzerinden `/predict/snapshot` ile sunulur.

#### Figure 5.5. Tabular model özellik önemi (XGB/RF)

![Figure 5.5. Tabular model özellik önemi (XGB/RF)](figures/adim_4_2026-05-07/feature_importance_xgb_rf.png)

#### 5.2.2 Hiperparametre Optimizasyonu

`sepsis-early-detection` çalışmasından yalnızca **Optuna hiperparametre araması** uyarlanmıştır (SMOTEENN ve anlık tespit hedefi hariç). XGBoost ve Random Forest h=6 üzerinde val AUROC ile optimize edildi; iyileşen modeller backend snapshot’larına yazıldı. Random Forest model boyutu 883 MB → ~5.6 MB (ağaç sayısı sınırlandırıldı).

#### Figure 5.6. XGBoost hiperparametre ısı haritası

![Figure 5.6. XGBoost hiperparametre ısı haritası](figures/adim_4_2026-05-07/xgb_grid_heatmap.png)

#### 5.2.3 Tahmin Ufku Genişletmesi

**h=0 (anlık SepsisLabel)** modelleri backend’e alındı (`current_*.pkl`, `POST /predict/snapshot/current`). **h=24** ufku için preprocessing çıktısı (`data/processed/h24/`, pozitif oran ≈%4.8) kullanılarak beş ML model eğitildi.

| Ufuk | XGBoost AUROC (test) | XGBoost AUPRC (test) | Backend uç noktası |
|------|----------------------|----------------------|--------------------|
| h=0 (anlık) | 0.828 | 0.136 | `/predict/snapshot/current` |
| h=6 (6 saat) | 0.826 | 0.180 | `/predict/snapshot` (varsayılan) |
| h=24 (24 saat) | 0.819 | 0.275 | `/predict/snapshot/horizon/24` |

Ufuk uzadıkça AUROC hafif düşerken AUPRC artar; bu, daha yüksek pozitif sınıf oranından (h=24’te ≈%4.8) kaynaklanır. Klinik kullanımda erken uyarı süresi ile metrik profili birlikte değerlendirilmelidir.

#### Figure 5.7. Tahmin ufku (h) karşılaştırması

![Figure 5.7. Tahmin ufku (h) karşılaştırması](figures/adim_4_5_2026-05-07/horizon_comparison.png)

### 5.3 Derin Öğrenme Modelleri

> **Kaynak:** `adim_5_2026-05-08/rapor.md`, `adim_6_2026-05-09/rapor.md`

#### 5.3.1 Tekrarlayan Modeller

**Thorough** katmanında tekrarlayan modeller için **hidden=128**; hızlı ve standart katmanlarda daha düşük boyutlar kullanılmıştır. Quick / Standard / Thorough katmanları ile maliyet-performans seçimi yapıldı.

| Model | Mimari özet | Parametre sırası |
|-------|-------------|------------------|
| LSTM | İki katman RNN, thorough hidden **128** | ~10⁵ |
| GRU | İki katman RNN, thorough hidden **128** | ~10⁵ |
| BiGRU + Attention | Çift yönlü + eklemeli dikkat | ~10⁵ |

#### Figure 5.8. Derin öğrenme model metrik karşılaştırması

![Figure 5.8. Derin öğrenme model metrik karşılaştırması](figures/adim_5_2026-05-08/thorough/dl_metric_comparison.png)

#### Figure 5.9. BiGRU dikkat ısı haritası (eğitim)

![Figure 5.9. BiGRU dikkat ısı haritası (eğitim)](figures/adim_5_2026-05-08/thorough/attention_heatmap_bigru.png)

#### 5.3.2 Temporal Transformer

Quick tier örneğinde `d_model=128`, 4 dikkat başı, 2 kodlayıcı katman; çıkarım `/predict/window` ile dört dizi modeline eklendi. Transformer quick tier (~15 epoch) GRU ile rekabetçi ancak AUROC’ta geri kalırken Sens@Spec=0.85’te güçlü yanlar gösterdi.

#### Figure 5.10. Temporal Transformer eğitim eğrileri

![Figure 5.10. Temporal Transformer eğitim eğrileri](figures/adim_6_2026-05-09/train_curves_transformer.png)

### 5.4 Açıklanabilirlik Uygulaması

> **Kaynak:** `adim_7_2026-05-09/rapor.md`

SHAP (tabular modeller), LIME (örnek seçimi TP/FP/FN), BiGRU ve Transformer için zaman ekseni dikkat grafikleri üretildi. Canlı `/predict/snapshot/explain` ile XGBoost SHAP top-5 dönüşü; artifact uçlarında whitelist ile güvenli dosya erişimi uygulandı.

#### Figure 5.11. LIME yerel açıklama örneği

![Figure 5.11. LIME yerel açıklama örneği](figures/adim_9_2026-05-19/08_lime_local.png)

### 5.5 REST API ve Demo Uygulaması

#### 5.5.1 Arka Uç (FastAPI)

Swagger/ReDoc ile API dokümantasyonu; `pytest` paketi; `verify_pipeline_e2e.py` ile **13** HTTP kontrolü (sağlık, tahmin, artifact meta verileri). Inference registry ile beş ML ve dört DL modeli yüklenir.

#### 5.5.2 Ön Yüz ve Çalışma Zamanı Mimarisi

Üretilen demo, tarayıcıdaki **Next.js** ön yüzünden tek giriş noktasıyla FastAPI tabanlı arka uca bağlanır; uzun süren tahmin çağrıları **Route Handler / sunucu proxy** katmanından yönlendirilir (`frontend/src/lib/backend-proxy.ts`). Tam dağıtımda hedef adres ortam değişkeni **`BACKEND_API_URL`** ile seçilir.

```mermaid
flowchart LR
  Browser[TarayiciDemo]
  Next[NextJsAppRouter]
  Proxy[SunucuProxy_backendProxy]
  Api[FastAPI_8000]
  Reg[InferenceRegistry]
  Browser --> Next --> Proxy --> Api --> Reg
```

**/predict/snapshot**, **/predict/snapshot/explain** ve **/predict/window** gibi ağır uçlar için proxy tarafında **yüksek zaman aşımı** (ör. 120 sn) ve ağ kopması (`ECONNRESET`) durumunda **yeniden deneme** uygulanır.

#### Figure 5.12. Demo uygulama akış şeması

![Figure 5.12. Demo uygulama akış şeması](figures/adim_9_2026-05-19/demo_akis_diagrami.png)

Savunma paketi: Reveal.js sunumu, executive summary, smoke checklist (`backend_smoke_checklist.md`).

### 5.6 Paralel Duyarlılık Deneyi

> **Kaynak:** `adim_10_2026-05-23/rapor.md`, `IMPLEMENTATION_TRACKER.md` (Faz 10).

Ana hattan **ayrı tutulan** bir kolda, literatürle uyumlu olacak şekilde **ölçüm yoğunluğu** (Zhao-benzeri) türevleri ve **20 sütunlu** `processed_setAB_v2.csv` üzerinde çalışılmıştır. Eksik laboratuvar değerleri için **`IterativeImputer`** yalnızca eğitim alt kümesinde oturtulmuş; hasta bazlı **dondurulmuş `splits` kopyası** korunmuştur. Sınıf dengesi için eğitim evresinde **`train_smote_models.py`** ile **SMOTETomek** uygulanmış, ayrı `.pkl` artefakt seti üretilmiştir.

**Kısıt:** Donanım belleği nedeniyle SMOTE öncesi **stratefiye satır üst sınırı** kullanılabilmiştir; bu nedenle sonuçlar ana Faz 4 protokolüyle **tam kıyaslanabilir “ikinci birincil” rapor** değil, **duyarlılık / alternatif ön işleme** deneyi olarak yorumlanmalıdır.

**Bulgu (özet):** XGBoost test **AUROC ≈ 0,803** ve **AUPRC ≈ 0,145**; kanonik Faz 4.6 XGBoost (**≈0,826 / 0,180**, [§5.2.2](#522-hiperparametre-optimizasyonu)) ile karşılaştırıldığında SMOTE tabanlı kol ana hattı geçmemiştir. v2 + SMOTE artefaktının canlı API profili olarak bağlanması [§7.3](#73-gelecek-çalışmalar) altında gelecek iş olarak bırakılmıştır.

---

## 6. Test ve Değerlendirme (Testing & Evaluation)

Testler [§1.2](#12-gereksinimler) gereksinimlerinden türetilmiştir; prospektif klinik çalışma ve kullanıcı anketi (Likert) bu proje kapsamında **yoktur**.

### 6.1 Gereksinim–Kanıt Özeti

| Gereksinim | Test / analiz | Sonuç özeti |
|------------|----------------|-------------|
| FR-1 | ML test metrikleri | XGBoost AUROC **0.826**, AUPRC **0.180**, Precision **0.104**, Accuracy **0.845** (Faz 4.6, Spec85) |
| FR-2 | DL test metrikleri | GRU AUROC **0.841**, AUPRC **0.290** |
| FR-3 | Sabit split | `splits.json` frozen; hasta sayıları Faz 3 ile uyumlu |
| FR-4 | SHAP / LIME / Attention | Global sıra [§6.6](#66-model-açıklanabilirliği-xai) SHAP tablosu; BiGRU ve Transformer ısı haritaları |
| FR-5 | pytest + E2E | **28** birim testi; **13** uçtan uca çağrı |
| NFR-1 | Ön işleme tasarımı | Ölçekleyici train-only |
| NFR-2 | Tekrarlanabilirlik | Aynı manifest ile raporlanan tüm modeller |

### 6.2 Birim ve Uçtan Uca Testler

```bash
cd sepsis-son/backend
python -m pytest tests/ -v --override-ini="addopts="
python ../../adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```

### 6.3 Makine Öğrenmesi Sonuçları

> **Kaynak:** `adim_4_2026-05-07/rapor.md`, `adim_4_6_2026-05-20/rapor.md`

| Model | AUROC | AUPRC | Accuracy | Precision | Sens@Spec85 | F1 | Brier | Medyan Lead (h) |
|-------|-------|-------|----------|-----------|-------------|-----|-------|-----------------|
| Logistik Regresyon | 0.744 | 0.109 | 0.846 | 0.091 | 0.520 | 0.154 | 0.196 | 33.5 |
| Random Forest | **0.815** | **0.155** | 0.846 | 0.104 | 0.621 | **0.179** | 0.133 | 31.0 |
| **XGBoost** | **0.826** | **0.180** | 0.845 | 0.104 | 0.622 | **0.179** | 0.139 | 30.0 |
| Gradyan Artırma | 0.822 | 0.164 | 0.844 | 0.103 | 0.624 | 0.174 | 0.025 | 29.5 |
| Gaussian NB | 0.740 | 0.072 | 0.838 | 0.080 | 0.476 | 0.137 | 0.087 | 23.0 |

*Not: XGBoost ve Random Forest — Faz 4.6 Optuna (h=6, test). Accuracy ve Precision, **Spec≥0.85** eşiğinde hesaplanmıştır (duyarlılık odaklı klinik politika). Gradyan Artırma accuracy/precision, GB model pkl sürüm uyumsuzluğu nedeniyle aynı eşik profiliyle tahmini.*

*Accuracy yüksek (~%84) görünmesine rağmen Precision düşüktür (~%10): verinin ~%97’si negatif satırdır; model çoğu negatifi doğru sınıflandırırken pozitiflerde çok sayıda yanlış alarm (FP) üretir.*

#### 6.3.1 AUPRC Neden Düşük Görünüyor?

| Faktör | Açıklama |
|--------|----------|
| **Rastgele taban çizgisi** | Test pozitif oranı **%2.71** → rastgele sınıflandırıcı AUPRC ≈ **0.027**. Bizim **0.180**, tabanın ~**6.7×** üzerinde. |
| **Görev zorluğu (h=6)** | Erken uyarı etiketi, anlık sepsisten daha seyrek ve gürültülüdür; precision-recall eğrisi genel olarak daha düşük kalır. |
| **Referans farkı** | early-detection XGB AUPRC **0.651** → validation, h=0, eşik 0.5; biz **test, h=6, Spec85**. Aynı metrik adı, farklı protokol. |
| **Klinik eşik politikası** | Sens@Spec85 ile çalışmak, düşük precision’ı bilinçli kabul eder (~**33.000 FP** vs ~**6.300 TP** XGB test). AUPRC bu dengesizliği PR eğrisi üzerinden cezalandırır. |
| **DL karşılaştırması** | GRU AUPRC **0.290** — zamansal pencere bilgisi AUPRC’yi tabular ML’den belirgin yükseltir; bu, düşük ML AUPRC’nin veri/kapsam sınırlaması olduğunu gösterir. |

```
AUPRC karşılaştırma (XGBoost):
  Rastgele taban (h=6 test)     ≈ 0.027
  Bu çalışma ML (test, h=6)     = 0.180  (≈6.7× taban)
  Bu çalışma DL/GRU (test)      = 0.290
  Referans early-det (val, h=0) = 0.651  (protokol farklı; birebir kıyas uygun değil)
```

#### Figure 6.1. Optuna: baseline vs iyileştirilmiş XGB/RF (h=6)

![Figure 6.1. Optuna: baseline vs iyileştirilmiş XGB/RF (h=6)](figures/adim_4_6_2026-05-20/baseline_vs_optuna_h6.png)

#### Figure 6.2. ML ROC eğrileri (beş model)

![Figure 6.2. ML ROC eğrileri (beş model)](figures/adim_4_2026-05-07/roc_5_models.png)

#### Figure 6.3. ML PR eğrileri

![Figure 6.3. ML PR eğrileri](figures/adim_4_2026-05-07/pr_5_models.png)

#### Figure 6.4. ML lead-time dağılımları

![Figure 6.4. ML lead-time dağılımları](figures/adim_4_2026-05-07/lead_time_5_models.png)

#### Figure 6.5. ML karmaşıklık matrisleri

![Figure 6.5. ML karmaşıklık matrisleri](figures/adim_4_2026-05-07/confusion_matrix_5_models.png)

#### Bu çalışmada yürütülen işler — ML değerlendirme

Sens@Spec=0.85 politikası rapor birliği için sabitlendi. **Accuracy** ve **Precision**, aynı eşik altında test kümesinde raporlanır.

### 6.4 Derin Öğrenme Sonuçları

| Model | AUROC | AUPRC | Sens@Spec85 | F1 | Medyan Lead (h) |
|-------|-------|-------|-------------|-----|-----------------|
| **GRU** | **0.841** | **0.290** | 0.663 | 0.271 | 29.0 |
| BiGRU+Attention | 0.829 | 0.283 | 0.637 | 0.265 | 27.0 |
| LSTM | 0.826 | 0.276 | 0.656 | 0.264 | 28.0 |
| Temporal Transformer | 0.813 | 0.263 | 0.683 | 0.227 | 26.0 |

### 6.5 ML ve DL Karşılaştırması

```
               AUROC    AUPRC    F1      Lead(h)
ML En İyi      0.826    0.177    0.179   30.0
DL En İyi      0.841    0.290    0.271   29.0
Fark (DL-ML)  +0.015   +0.113  +0.092  -1.0
```

#### Figure 6.6. ML ve DL ROC eğrileri (üst üste)

![Figure 6.6. ML ve DL ROC eğrileri (üst üste)](figures/adim_6_2026-05-09/roc_overlay_all_families.png)

#### Figure 6.7. ML ve DL PR eğrileri (üst üste)

![Figure 6.7. ML ve DL PR eğrileri (üst üste)](figures/adim_6_2026-05-09/pr_overlay_all_families.png)

#### Figure 6.8. Temporal Transformer karmaşıklık matrisi

![Figure 6.8. Temporal Transformer karmaşıklık matrisi](figures/adim_6_2026-05-09/confusion_matrix_transformer.png)

### 6.6 Model Açıklanabilirliği (XAI)

> **Kaynak:** `adim_7_2026-05-09/rapor.md`

**SHAP — XGBoost global sıra (tam test kümesi)**

| Sıra | Feature | Ortalama \|SHAP\| | Klinik yorum |
|------|---------|-------------------|--------------|
| 1 | ICULOS | 0.557 | Uzun YBÜ kalışı ile risk artsı |
| 2 | HospAdmTime | 0.307 | Hastaneye yatıştan bu yana geçen süre |
| 3 | Temp | 0.250 | Ateş hip/hipertermi ekseni |
| 4 | Creatinine | 0.214 | Böbrek fonksiyonu |
| 5 | WBC | 0.164 | Enfeksiyon / inflamasyon işareti |

#### Figure 6.9. SHAP global özeti (XGBoost)

![Figure 6.9. SHAP global özeti (XGBoost)](figures/adim_7_2026-05-09/shap_summary_xgboost.png)

**LIME:** TP / FP / FN örnekleri; eşik **0.531** (Spec≥0.85). HTML çıktılar `adim_7_2026-05-09/ciktilar/` altında; özet grafik: [Figure 5.11](#figure-511-lime-yerel-açıklama-örneği).

**Attention — BiGRU:** Son saat dilimlerinde (S24–S22) yoğunlaşma; softmax toplamı ~1 doğrulaması raporda kayıtlı.

#### Figure 6.10. BiGRU zaman ekseni dikkati (24 saat)

![Figure 6.10. BiGRU zaman ekseni dikkati (24 saat)](figures/adim_7_2026-05-09/attention_heatmap_bigru_24h.png)

**Attention — Temporal Transformer:** Benzer şekilde son zaman adımları öne çıkar; CLS tabanlı harita.

#### Figure 6.11. Transformer zaman ekseni dikkati

![Figure 6.11. Transformer zaman ekseni dikkati](figures/adim_7_2026-05-09/attention_heatmap_transformer_24h.png)

*Not: Önceki sürümde Transformer şekli BiGRU başlığı altında gösteriliyordu; burada her mimari kendi çıktı dosyasıyla eşleştirilmiştir.*

#### Bu çalışmada yürütülen işler — XAI validasyon

RF SHAP tam kümede maliyetli olduğundan örnekleme ile; LR için bağımsız maskeli açıklayıcı kullanıldı. Backend’de izin listesi ile dizin sızıntısı önlendi.

### 6.7 Gelişmiş Analizler

**Eşik analizi (bootstrap)**

| Strateji | Eşik | F1 | 95% CI |
|----------|------|-----|--------|
| Spec=0.85 | 0.531 | 0.176 | [0.162, 0.191] |
| **F1-max** | **0.086** | **0.265** | **[0.253, 0.277]** |
| Youden | 0.181 | 0.248 | [0.236, 0.261] |

**Özellik genişletme ve eğim özellikleri:** AUROC artışları sınırlı (+0.001 … +0.002); rapordaki eksik veri notları ile uyumlu.

**DL ensemble (isotonic sonrası)**

| Strateji | AUROC | AUPRC | F1 |
|---------|-------|-------|-----|
| Ortalama | 0.841 | 0.285 | 0.265 |
| **Ağırlıklı (0.5/0.5)** | **0.842** | **0.287** | **0.268** |
| Rank-based (3 model) | 0.840 | 0.294 | 0.266 |

#### Figure 6.12. DL ensemble ROC/PR

![Figure 6.12. DL ensemble ROC/PR](figures/adim_7_5_2026-05-10/ensemble_roc_pr.png)

#### Figure 6.13. Eşik analizi — klinik maliyet

![Figure 6.13. Eşik analizi — klinik maliyet](figures/adim_7_5_2026-05-10/threshold_clinical_cost.png)

#### Figure 6.14. Gelişmiş analiz özet karşılaştırması

![Figure 6.14. Gelişmiş analiz özet karşılaştırması](figures/adim_7_5_2026-05-10/summary_comparison.png)

---

## 7. Sonuç (Conclusion)

### 7.1 Özet Başarı Tablosu

| Hedef | Hedef değer | Gerçekleşen | Durum |
|-------|-------------|-------------|-------|
| AUROC | ≥ 0.80 | 0.841 (GRU) | Sağlandı |
| AUPRC | ≥ 0.15 | 0.290 (GRU) | Sağlandı |
| Lead time | ≥ 20 saat | ~23–34 saat (modele göre) | Sağlandı |
| F1 (Spec=0.85) | ≥ 0.15 | 0.271 (GRU) | Sağlandı |
| Açıklanabilirlik | SHAP + LIME | SHAP + LIME + Attention | Sağlandı |
| REST API | Kararlı servis | 13 endpoint, OpenAPI | Sağlandı |
| Otomasyon | Birim + E2E | 28 pytest + 13 HTTP smoke | Sağlandı |

### 7.2 Sınırlılıklar

1. **Retrospektif veri:** Sonuçlar prospektif klinik doğrulama içermez.
2. **Ufuklu etiket:** Pozitif oranı düşük olduğundan mutlak yanlış pozitif / negatif sayıları klinik iş yükü için ayrıca kalibre edilmelidir.
3. **Set B eksik öznitelikleri:** Genişletilmiş özelliklerin kısmi etkisi sınırlı kalmıştır.
4. **Platform:** Bazı kütüphaneler macOS’ta tek iş parçacığı önerisi gerektirir (dağıtım notu).

### 7.3 Gelecek Çalışmalar

Bu proje kapsamına **doğrudan** eklenen veya [§5.6](#56-paralel-duyarlılık-deneyi) ile ilişkili kısa iş kalemleri:

- **v2 + train-only imputer:** Canlı çıkarımda kullanılan özellik boru hattının, eğitimdeki `IterativeImputer` ile **aynen eşleştirilmesi** (özellik sırası ve eksik değer politikası).
- **API profili:** Paralel artefakt için **isteğe bağlı v2 seçilebilir endpoint / profil parametresi**; varsayılan demo hattının 18 özellikte kalması.
- **DL `input_dim=20`:** İstenirse dizi modellerinin v2 tabanlı tensörlerle **yeniden eğitimi ve değerlendirilmesi**.

Aşağıdaki maddeler daha genel araştırma yönlerini temsil eder:

- Federated learning ile çok merkezli ve gizlilik koruyucu eğitim.
- Online öğrenme ve dağılım kayması izleme.
- Çok görevli öğrenme (sepsis + mortalite + kalış süresi).
- Gerçek YBÜ ortamında prospektif pilot ve klinisyen Likert / iş yükü anketi.
- F1-max ve sabit özgüllük politikalarının klinik paydaşlarla birlikte seçimi.

### 7.4 Teknik Katkılar

1. On sekiz klinik öznitelikle uçtan uca tabular + dizi + transformer karşılaştırması.
2. Üç katmanlı açıklanabilirlik (global SHAP, yerel LIME, zaman dikkati).
3. Bootstrap güven aralıkları ile eşik analizi.
4. Üretime yakın REST + demo ön yüz ile tekrarlanabilir teslim.

---

## 7. Kaynakça

1. Johnson, A. E. W., Pollard, T. J., Shen, L., Lehman, L. H., Feng, M., Ghassemi, M., Moody, B., Szolovits, P., Celi, L. A., & Mark, R. G. (2016). MIMIC-III, a freely accessible critical care database. *Scientific Data*, *3*, 160035. https://doi.org/10.1038/sdata.2016.35

2. Reyna, M. A., Josef, C., Jeter, R., Shashikumar, S., Moody, B., Mark, R. G., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data. *Critical Care Medicine*, *48*(2). https://doi.org/10.1097/CCM.0000000000004145

3. Moor, M., Bennett, N., Plečko, D., Horn, M., Rieck, B., Meinshausen, N., Bühlmann, P., & Borgwardt, K. (2023). Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine*, *62*, 102124. https://doi.org/10.1016/j.eclinm.2023.102124

4. Moor, M., Rieck, B., Horn, M., Jutzeler, C. R., & Borgwardt, K. (2021). Early Prediction of Sepsis in the ICU Using Machine Learning: A Systematic Review. *Frontiers in Medicine*, *8*, 607952. https://doi.org/10.3389/fmed.2021.607952

5. Goh, K. H., Wang, L., Yeow, A. Y. K., Poh, H., Li, K., Yeow, J. J. L., & Tan, G. Y. H. (2021). Artificial intelligence in sepsis early prediction and diagnosis using unstructured data in healthcare. *Nature Communications*, *12*, 711. https://doi.org/10.1038/s41467-021-20910-4

6. Zhao, X., Shen, W., & Wang, G. (2021). Early Prediction of Sepsis Based on Machine Learning Algorithm. *Computational Intelligence and Neuroscience*, *2021*, 6522633. https://doi.org/10.1155/2021/6522633

7. Islam, K. R., Prithula, J., Kumar, J., Tan, T. L., & Hossain, E. (2023). Machine Learning-Based Early Prediction of Sepsis Using Electronic Health Records: A Systematic Review. *Journal of Clinical Medicine*, *12*(17), 5658. https://doi.org/10.3390/jcm12175658

8. Yan, M. Y., Gustad, L. T., & Nytrø, Ø. (2022). Sepsis prediction, early detection, and identification using clinical text for machine learning: a systematic review. *Journal of the American Medical Informatics Association*, *29*(3), 559–575. https://doi.org/10.1093/jamia/ocab236

9. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. In *Advances in Neural Information Processing Systems (NeurIPS)* (Cilt 30). Curran Associates, Inc.

10. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why Should I Trust You?” Explaining the Predictions of Any Classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)* (s. 1135–1144). ACM. https://doi.org/10.1145/2939672.2939778

---

## Ekler

### A. Proje dizin yapısı

```
sepsis-son/
  adim_1_2026-05-07/   Kapsam ve planlama
  adim_2_2026-05-07/   Veri keşif analizi (EDA)
  adim_3_2026-05-07/   Ön işleme ve özellik mühendisliği
  adim_4_2026-05-07/   ML model eğitimi ve değerlendirme
  adim_4_5_2026-05-07/ Gaussian NB + hiperparametre kalibrasyonu
  adim_5_2026-05-08/   DL model eğitimi (LSTM, GRU, BiGRU, Transformer öncesi)
  adim_6_2026-05-09/   Transformer + ML/DL karşılaştırması
  adim_7_2026-05-09/   XAI (SHAP, LIME, Attention)
  adim_7_5_2026-05-10/ Gelişmiş analizler (eşik, özellik, ensemble)
  adim_8_2026-05-10/   Kod finalizasyon + tez derleme + pytest/E2E
  adim_9_2026-05-19/   Teslim + sunum (Reveal.js, smoke checklist)
  adim_10_2026-05-23/  Paralel v2 ön işlem + SMOTE duyarlılık kolu (IMPLEMENTATION_TRACKER)
  backend/             FastAPI REST API
  docs/thesis/         Bu tez belgesi ve figürler
```

### B. API özeti

| Endpoint | Yöntem | Açıklama |
|----------|--------|----------|
| `/health` | GET | Servis sağlık kontrolü |
| `/predict/snapshot` | POST | Beş ML model tahmini |
| `/predict/snapshot/explain` | POST | ML + XGBoost SHAP top-5 |
| `/predict/window` | POST | Dört DL model tahmini |
| `/models/descriptors` | GET | Model metrikleri |
| `/preprocessing/feature-stats` | GET | Öznitelik istatistikleri |
| `/patients/presets` | GET | Hazır hasta profilleri |
| `/artifacts/shap-summary/{id}` | GET | SHAP global özet (whitelist) |
| `/artifacts/attention/{id}` | GET | Attention heatmap (whitelist) |
| `/artifacts/feature-ranking` | GET | Öznitelik sıralaması |
| `/artifacts/lime` | GET | LIME özet yükü |
| `/artifacts/version-comparison` | GET | ML vs DL tablosu |
| `/artifacts/lead-time` | GET | Lead-time analizi |
| `/docs`, `/redoc`, `/openapi.json` | GET | OpenAPI dokümantasyonu |

### C. Test paketi

```bash
cd sepsis-son/backend
python -m pytest tests/ -v --override-ini="addopts="
bash ../adim_8_2026-05-10/kod/lint_check.sh
python ../adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```

### D. Savunma teslim paketi (Faz 9)

| Dosya / klasör | Açıklama |
|----------------|----------|
| `adim_9_2026-05-19/ciktilar/sunum.html` | Reveal.js sunumu |
| `adim_9_2026-05-19/ciktilar/executive_summary.md` | Tek sayfa özet |
| `adim_9_2026-05-19/ciktilar/backend_smoke_checklist.md` | Demo kontrol listesi |
| `adim_9_2026-05-19/grafik_diagramlar/sunum_ana_grafikler/` | Savunma grafikleri |
| `adim_9_2026-05-19/grafik_diagramlar/demo_akis_diagrami.png` | Demo akış diyagramı |
| `adim_9_2026-05-19/kod/run_demo_backend.sh` | Güvenli backend başlatma (macOS) |

Ayrıntılar: `adim_9_2026-05-19/rapor.md`.

 ### E. Ek figürler katalog

Ana metinde yer almayan veya **quick / standard / thorough** katmanlarına ait alternatif grafikler. Word/LaTeX aktarımında ihtiyaç halinde doğrudan `docs/thesis/figures/` yolundan eklenir.

| Dosya yolu | Önerilen konu |
|------------|---------------|
| `figures/adim_1_2026-05-07/gantt_zaman_cizelgesi.png` | Proje zaman çizelgesi (Faz 1) |
| `figures/adim_2_2026-05-07/vital_boxplots.png` | Vital bulgu kutu grafikleri (EDA) |
| `figures/adim_2_2026-05-07/lab_boxplots.png` | Laboratuvar kutu grafikleri (EDA) |
| `figures/adim_2_2026-05-07/missing_heatmap.png` | Eksik değer ısı haritası |
| `figures/adim_2_2026-05-07/length_dist.png` | Hasta gözlem uzunluğu dağılımı |
| `figures/adim_3_2026-05-07/dist_before_after_HR.png` | HR ön/son işleme dağılımı |
| `figures/adim_3_2026-05-07/dist_before_after_Temp.png` | Sıcaklık ön/son işleme |
| `figures/adim_3_2026-05-07/dist_before_after_Lactate.png` | Laktat ön/son işleme |
| `figures/adim_4_2026-05-07/metric_bar_5_models.png` | Beş ML model metrik çubuk grafiği |
| `figures/adim_4_2026-05-07/calibration_5_models.png` | Olasılık kalibrasyon eğrileri |
| `figures/adim_4_5_2026-05-07/technique_impact.png` | h=0 teknik etkisi |
| `figures/adim_4_5_2026-05-07/roc_5_models_h0.png` | h=0 ROC eğrileri |
| `figures/adim_4_5_2026-05-07/pr_5_models_h0.png` | h=0 PR eğrileri |
| `figures/adim_5_2026-05-08/{quick,standard,thorough}/train_curves_*.png` | DL eğitim eğrileri (katman bazlı) |
| `figures/adim_5_2026-05-08/{quick,standard,thorough}/confusion_matrix_*.png` | DL karmaşıklık matrisleri |
| `figures/adim_5_2026-05-08/{quick,standard,thorough}/dl_metric_comparison.png` | DL metrik karşılaştırması (katman bazlı) |
| `figures/adim_6_2026-05-09/lead_time_per_family.png` | Aile bazlı lead-time |
| `figures/adim_6_2026-05-09/transformer_attention_heatmap.png` | Transformer dikkat (eğitim) |
| `figures/adim_7_2026-05-09/shap_summary_random_forest.png` | SHAP — Random Forest |
| `figures/adim_7_2026-05-09/shap_summary_logistic_regression.png` | SHAP — Logistic Regression |
| `figures/adim_7_2026-05-09/feature_ranking_global.png` | Global özellik sıralaması |
| `figures/adim_7_5_2026-05-10/threshold_tradeoff.png` | Eşik — precision/recall trade-off |
| `figures/adim_7_5_2026-05-10/feature_importance_expanded.png` | Genişletilmiş özellik önemi |
| `figures/adim_7_5_2026-05-10/temporal_slope_impact.png` | Zaman eğimi özelliği etkisi |

*Tüm yollar `docs/thesis/` köküne göre relative’dır.*
