# Sepsis Erken Tahmin Sistemi — Tez Belgesi

**Başlık:** Yoğun Bakım Hastalarında Sepsis Riskinin Makine Öğrenmesi ve Derin Öğrenme Yöntemleriyle Erken Tahmini  
**Tarih:** 2026-05-19  
**Proje:** sepsis-son (Faz 1–9)

Bu belge, girişten kaynakçaya kadar akademik rapor şablonuna uygun biçimde düzenlenmiştir: **Giriş** (problem + gereksinimler), **İlgili çalışmalar**, **Analiz ve tasarım** (soyut), **Uygulama**, **Test ve sonuçlar**, **Sonuç ve gelecek çalışmalar**, **Kaynakça**.

---

## İçindekiler

1. [Giriş](#1-giriş)
2. [İlgili Çalışmalar](#2-i̇lgili-çalışmalar)
3. [Analiz ve Tasarım](#3-analiz-ve-tasarım)
4. [Uygulama](#4-uygulama)
5. [Test ve Sonuçlar](#5-test-ve-sonuçlar)
6. [Sonuç ve Gelecek Çalışmalar](#6-sonuç-ve-gelecek-çalışmalar)
7. [Kaynakça](#7-kaynakça)

---

## 1. Giriş

### 1.1 Genel çerçeve ve motivasyon

Yoğun bakım ünitelerinde (YBÜ) sepsis mortalite ve morbiditenin önemli nedenlerinden biridir. Erken uyarı sistemleri, klinik gözlem ve laboratuvar akışına ek olarak risk skorları üreterek müdahale penceresini genişletebilir. Bu proje, **PhysioNet Computing in Cardiology Challenge 2019** kapsamında yayımlanan yoğun bakım zaman serisi verisi üzerinden **gelecek ufku** içinde sepsis gelişimini tahmin etmeyi ve üretilen kararların **açıklanabilir** olmasını hedefler.

Motivasyon üç başlıkta toplanır: (i) dengesiz sınıflar altında anlamlı **AUPRC** ve klinik olarak bağlanabilir **duyarlılık / özgüllük** dengesi; (ii) tabular ve dizisel (pencereli) modellerin birlikte değerlendirilmesi; (iii) araştırma prototipinin REST tabanlı bir **demo** ile son kullanıcıya yaklaştırılması.

### 1.2 Problem tanımı

**Çözülen problem:** Saatlik hasta gözlemleri ve demografik özniteliklerden yola çıkarak, önceden tanımlı bir **ufuk** (ör. 6 saat) içinde sepsis başlangıcı gelişip gelişmeyeceğini ikili sınıflandırma olarak tahmin etmek.

**Bağlam:** Veri, çoklu merkez yoğun bakım kayıtlarından türetilmiş ham gözlem akışlarıdır; hasta kimlikleri anonimleştirilmiştir. Tahmin bir **anlık kesit** (tabular snapshot) veya **son W saatlik pencere** (derin öğrenme) üzerinden yapılabilir. Model çıktıları doğrudan tanı yerine **destek karar** amaçlıdır; prospektif klinik doğrulama bu çalışmanın kapsamı dışındadır.

### 1.3 Gereksinimler

**Fonksiyonel gereksinimler**

| Kimlik | Gereksinim |
|--------|------------|
| FR-1 | Tabular kesitte en az beş klasik ML modeli ile olasılık skoru üretimi |
| FR-2 | 24 saatlik pencerede en az dört dizi modeli (ör. tekrarlayan ağlar + zaman eksenli dikkat/transformer ailesi) ile skor üretimi |
| FR-3 | Sabit hasta düzeyinde eğitim / doğrulama / test bölünmesi ile raporlanabilir metrikler |
| FR-4 | Global önem (tabular), yerel örnek açıklaması ve zaman ekseni dikkat görselleştirmesi sunumu |
| FR-5 | HTTP üzerinden tahmin ve meta veri servisleri; demo arayüzünde snapshot ve pencereli tahmin gösterimi |

**Fonksiyonel olmayan gereksinimler**

| Kimlik | Gereksinim |
|--------|------------|
| NFR-1 | Öznitelik ölçekleyicisinin yalnızca eğitim verisine oturtulması (veri sızıntısı önleme) |
| NFR-2 | Bölünme manifestinin dondurulması (`frozen`) ve tüm deneylerde tekrar kullanımı |
| NFR-3 | API için otomatik birim test ve uçtan uca duman testleri ile regresyon kontrolü |
| NFR-4 | Proje çıktılarının faz bazlı klasörlerde (`adim_*`) izlenebilir olması |

**Yazılım ve donanım**

- Geliştirme: macOS üzerinde Python çalışma ortamı; çok iş parçacıklı kütüphane uyarıları için tek iş parçacığı kısıtlaması notları (ör. OpenMP).
- Çalışma zamanı: Python 3.x, derin öğrenme için GPU isteğe bağlı (CPU ile de eğitim / çıkarım mümkün olacak şekilde ölçeklendirilmiş katmanlar).
- Sunum katmanı: web çatısı ile REST arka uç ve tarayıcı tabanlı ön yüz.

### 1.4 Gereksinim–test izlenebilirlik özeti

Tablo [§5.1](#51-gereksinim-kanıt-özeti) ile genişletilir; burada özet bağlantı verilir.

| Gereksinim | İzlenecek kanıt (test / ölçüm) |
|------------|--------------------------------|
| FR-1, FR-3 | ML AUROC, AUPRC, Sens@Spec=0.85, F1; lead-time dağılımları |
| FR-2 | DL AUROC / AUPRC; dört model çıkarımı API üzerinden |
| NFR-1–NFR-2 | Ön işleme raporu ve dondurulmuş bölünme dosyası tutarlılığı |
| FR-4 | SHAP özeti, LIME örnekleri, attention görselleri |
| FR-5 | pytest senaryoları; 13 uçtan uca HTTP kontrolü |
| NFR-3 | `pytest` raporu; `verify_pipeline_e2e.py` çıktısı |

---

## 2. İlgili Çalışmalar

> **Kaynak:** `adim_2_2026-05-07/rapor.md`, `papers/`, PhysioNet Challenge 2019 özeti.

### 2.1 Klasik ML yaklaşımları

| Çalışma | Yöntem | AUROC |
|---------|--------|-------|
| Reyna et al. (2019) | XGBoost | 0.80 |
| Moor et al. (2021) | Çok merkezli derin öğrenme (self-attention) | 0.847 (iç doğrulama) |
| Bu çalışma (ML) | XGBoost | **0.822** |
| Bu çalışma (ML) | XGBoost (h=6, Optuna) | **0.826** |

### 2.2 Derin öğrenme yaklaşımları

Zaman serisi yapısını modellemek için tekrarlayan mimariler ve zaman eksenli transformer tarzı bloklar literatürde sık kullanılmaktadır. Bu çalışmada **GRU** tabanlı dizi modeli en yüksek **AUROC (0.841)** ve **AUPRC (0.290)** değerlerini vermiştir.

### 2.3 Sınıf dengesizliği ve hedef tanımı

Hasta düzeyinde sepsis prevalansı yaklaşık **%7.27** iken, ufuklu ikili hedef (**HorizonLabel**, örn. 6 saat) pozitif oranı yaklaşık **%2.71** civarındadır [kaynak: `adim_3_2026-05-07/rapor.md`]. Bu ayrım, yüksek AUROC ile düşük mutlak F1’in birlikte görülebileceğini açıklar; gelişmiş analizlerde eşik seçimi ve ensemble ile denge aranmıştır.

**AUPRC yorumu:** İkili sınıflandırmada rastgele bir sınıflandırıcının AUPRC’si pozitif sınıf oranına yaklaşır (bizde test kümesinde **≈0.027**). XGBoost AUPRC **0.180** değeri, rastgele taban çizgisinin yaklaşık **6–7 kat** üzerindedir; mutlak değer düşük görünse de dengesiz veride beklenen bir profildir. Anlık tespit (h=0) ve validation seti üzerinde raporlanan referans çalışmalardaki yüksek AUPRC (ör. **0.65**) doğrudan kıyaslanmamalıdır — görev tanımı, değerlendirme seti ve metodoloji farklıdır ([§5.3.1](#531-auprc-neden-düşük-görünüyor)).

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

Aynı Optuna tekniği h=6 protokolünde test AUROC’u XGBoost için **0.822 → 0.826**, Random Forest için **0.798 → 0.815** düzeyine taşımıştır (`adim_4_6_2026-05-20/rapor.md`). early-detection ile kalan AUROC farkı (~0.13) esas olarak **görev tanımı ve özellik seti** farkından kaynaklanır; erken teşhis senaryosunda bu fark kabul edilebilir bir metodolojik tercihtir.

---

## 3. Analiz ve Tasarım

Bu bölüm **işletim sistemi, programlama dili ve üçüncü parti kütüphane adlarından bağımsız** olarak yazılmıştır; farklı platform ekiplerine dağıtılabilir bir mimari analiz sunar. Gerçek bileşen adları [§4](#4-uygulama) altında verilir.

### 3.1 Paydaşlar ve kullanım durumları

- **Klinisyen / demosu kullanan kullanıcı:** Anlık hasta özniteliklerini girer veya ön tanımlı profillerden seçer; risk skoru ve açıklama özetini okur.
- **Veri mühendisi:** Ham gözlem akışını işlenmiş tablo ve tensör formatına dönüştürür; bölünme manifestini üretir.
- **Model mühendisi:** Tabular ve dizi modellerini eğitir; metrikleri sabit test kümesinde raporlar.
- **Sistem entegratörü:** Tahmin ve meta veri uçlarını uygulama ön yüzüne bağlar.

### 3.2 Kavramsal iş akışı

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

### 3.3 Ufuk etiketi ve pencere üretimi — sözde kod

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

### 3.4 Etkileşim sırası (tahmin + kısa açıklama)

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

### 3.5 Kavramsal bileşenler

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

### 3.6 Basit uyarı durumu (durum modeli)

```mermaid
stateDiagram-v2
  [*] --> Izleme
  Izleme --> YuksekRisk: skor_esik_ustu
  YuksekRisk --> Izleme: kullanici_sifirlama
```

### 3.7 Kalıcı veri — kavramsal varlıklar

İlişkisel bir üretim veritabanı kullanılmamıştır; sistem **dosya tabanlı çıktılar** (işlenmiş tablo, tensör arşivi, dondurulmuş bölünme, model ağırlıkları, şekil dosyaları) ile çalışır. Kavramsal olarak aşağıdaki varlıklar tanımlanabilir:

```mermaid
erDiagram
  HASTA ||--o{ GOZLEM_SATIRI : zamanIcinde
  BOLUM_MANIFESTI ||--|{ HASTA : trainValTestAtamasi
  ISLENMIS_TABLO ||--o{ GOZLEM_SATIRI : turetilmis
  PENCERE_TENSORU ||--|{ HASTA : egitimAltKumesi
  MODEL_AGIRLIK ||--|| EGITIM_KOSULU : sabitSplitAltinda
```

---

## 4. Uygulama

Bu bölümde fiziksel veri kaynağı, kullanılan araç zinciri, faz çıktıları ve arayüz görselleri yer alır. Dil ve kütüphane adları burada **bilinçli** olarak verilir; tasarım özeti [§3](#3-analiz-ve-tasarım) altındadır.

### 4.1 Teknoloji yığını ve kütüphaneler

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

### 4.2 Genel mimari şekil

![Sistem mimarisi](figures/adim_1_2026-05-07/mimari_genel.png)

### 4.3 Veri kaynağı ve ön işleme

> **Kaynak:** `adim_2_2026-05-07/`, `adim_3_2026-05-07/`

- **Kaynak:** PhysioNet Challenge 2019 ICU verisi; PSV (pipe-separated) dosyalar.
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

**Ön işleme özeti:** sekiz adımlı boru hattı — birleştirme, yüksek eksiklikli sütun elemesi, hasta içi ileri/geri doldurma, seçili laboratuvar alanlarında log dönüşümü, **yalnızca eğitim** kümesinde ölçekleyici oturtma, cinsiyet kodlama, ufuk etiketi, **W=24 / stride=6** ile kayan pencere (`windows_train.npz`: **94.535 × 24 × 18**).

```
Özet (Faz 3): Train pencereleri 94535; hasta bazlı split frozen; HorizonLabel hedefi.
```

![Split görselleştirme](figures/adim_3_2026-05-07/train_val_test_split.png)

![Pipeline akışı](figures/adim_3_2026-05-07/pipeline_flow.png)

#### Bu çalışmada yürütülen işler — veri (Faz 2–3)

EDA ile çok sayıda öznitelikte **>%80 ham eksiklik** tespit edildi; eleme kararı, kanıtlanmış sütun listesi ile uyumlu tutuldu. `splits.json` **frozen** olarak Faz 4–7 boyunca sabitlendi. pandas 2.x uyumu için grup içi doldurma `transform` ile yapıldı.

### 4.4 Makine öğrenmesi ve backend entegrasyonu

> **Kaynak:** `adim_4_2026-05-07/rapor.md`

Beş tabular model Spesifite≈0.85 politika eşiğinde raporlandı; XGBoost için hiperparametre ızgarası ve `scale_pos_weight`; diğer modellerde sınıf ağırlıkları kullanıldı. Anlık kesit çıkarımı REST üzerinden `/predict/snapshot` ile sunulur.

#### Bu çalışmada yürütülen işler — ML (Faz 4)

`train_5_models.py` ile beş model eğitildi; `snapshot_thresholds.json` ile sabit eşikler backend’e bağlandı. Gaussian NB için düşük olasılık ve özel eşik notları raporda belgelendi.

#### Bu çalışmada yürütülen işler — ML iyileştirme (Faz 4.6)

`sepsis-early-detection` çalışmasından yalnızca **Optuna hiperparametre araması** uyarlanmıştır (SMOTEENN ve anlık tespit hedefi hariç). XGBoost ve Random Forest h=6 üzerinde val AUROC ile optimize edildi; iyileşen modeller backend snapshot’larına yazıldı. Random Forest model boyutu 883 MB → ~5.6 MB (ağaç sayısı sınırlandırıldı).

#### Bu çalışmada yürütülen işler — Tahmin ufku genişletmesi (Faz 4.7)

> **Kaynak:** `adim_4_7_2026-05-23/rapor.md`

Faz 4.5’te akademik olarak raporlanan **h=0 (anlık SepsisLabel)** modelleri backend’e alındı (`current_*.pkl`, `POST /predict/snapshot/current`). **h=24** ufku için Faz 3’te üretilmiş preprocessing çıktısı (`data/processed/h24/`, pozitif oran ≈%4.8) kullanılarak beş ML model eğitildi ve `horizon24_*.pkl` olarak kaydedildi.

| Ufuk | XGBoost AUROC (test) | XGBoost AUPRC (test) | Backend uç noktası |
|------|----------------------|----------------------|--------------------|
| h=0 (anlık) | 0.828 | 0.136 | `/predict/snapshot/current` |
| h=6 (6 saat) | 0.826 | 0.180 | `/predict/snapshot` (varsayılan) |
| h=24 (24 saat) | 0.819 | 0.275 | `/predict/snapshot/horizon/24` |

Ufuk uzadıkça AUROC hafif düşerken AUPRC artar; bu, daha yüksek pozitif sınıf oranından (h=24’te ≈%4.8) kaynaklanır. Klinik kullanımda erken uyarı süresi ile metrik profili birlikte değerlendirilmelidir.

### 4.5 Derin öğrenme ve transformer

> **Kaynak:** `adim_5_2026-05-08/rapor.md`, `adim_6_2026-05-09/rapor.md`

**Thorough** katmanında tekrarlayan modeller için **hidden=128**; hızlı ve standart katmanlarda daha düşük boyutlar kullanılmıştır (bkz. eğitim betiği tier tablosu). Raporlanan test metrikleri thorough çıktılarıyla uyumludur.

**Temporal Transformer** (Faz 6): quick tier örneğinde `d_model=128`, 4 dikkat başı, 2 kodlayıcı katman; çıkarım `/predict/window` ile dört dizi modeline eklendi.

| Model | Mimari özet | Parametre sırası |
|-------|-------------|------------------|
| LSTM | İki katman RNN, thorough hidden **128** | ~10⁵ |
| GRU | İki katman RNN, thorough hidden **128** | ~10⁵ |
| BiGRU + Attention | Çift yönlü + eklemeli dikkat | ~10⁵ |
| Temporal Transformer | CLS tabanlı kodlayıcı, **d_model=128** | ~10⁵ |

![DL metrik karşılaştırması](figures/adim_5_2026-05-08/thorough/dl_metric_comparison.png)

![BiGRU attention ısı haritası](figures/adim_5_2026-05-08/thorough/attention_heatmap_bigru.png)

#### Bu çalışmada yürütülen işler — DL (Faz 5–6)

Quick / Standard / Thorough katmanları ile maliyet-performans seçimi yapıldı. Transformer quick tier (~15 epoch) GRU ile rekabetçi ancak AUROC’ta geri kalırken Sens@Spec=0.85’te güçlü yanlar gösterdi; backend model kayıt defteri dördüncü dizi modeli ile güncellendi.

### 4.6 Açıklanabilirlik ve gelişmiş analizler

> **Kaynak:** `adim_7_2026-05-09/rapor.md`, `adim_7_5_2026-05-10/rapor.md`

SHAP (tabular modeller), LIME (örnek seçimi TP/FP/FN), BiGRU ve Transformer için zaman ekseni dikkat grafikleri üretildi. Faz 7.5’te eşik analizi, özellik genişletme, eğim özellikleri ve isotonic sonrası ensemble değerlendirildi.

#### Bu çalışmada yürütülen işler — XAI ve analiz (Faz 7–7.5)

Canlı `/predict/snapshot/explain` ile XGBoost SHAP top-5 dönüşü; artifact uçlarında whitelist ile güvenli dosya erişimi uygulandı.

### 4.7 Kalite, dokümantasyon ve teslim (Faz 8–9)

Swagger/ReDoc ile API dokümantasyonu; `pytest` paketi; `verify_pipeline_e2e.py` ile **13** HTTP kontrolü (sağlık, tahmin, artifact meta verileri). Savunma paketi: Reveal.js sunumu, executive summary, smoke checklist, grafik klasörü.

#### Bu çalışmada yürütülen işler — teslim

Faz 9 kapsamında demo akış diyagramı ve sunum görselleri üretildi; `backend_smoke_checklist.md` ile manuel doğrulama adımları sabitlendi.

### 4.8 Arayüz ve demo görselleri

Aşağıdaki görseller savunma paketinden alınmıştır (tam ekran uygulama yerine demo akışı ve LIME özet görseli).

![Demo akış şeması](../../adim_9_2026-05-19/grafik_diagramlar/demo_akis_diagrami.png)

*Şekil: Demo senaryosu — ön yüz rotaları ve backend kontrolleri.*

![LIME yerel örnek özeti](../../adim_9_2026-05-19/grafik_diagramlar/sunum_ana_grafikler/08_lime_local.png)

*Şekil: LIME ile yerel açıklama örneği (sunum grafiği).*

---

## 5. Test ve Sonuçlar

Testler [§1.3](#13-gereksinimler) gereksinimlerinden türetilmiştir; prospektif klinik çalışma ve kullanıcı anketi (Likert) bu proje kapsamında **yoktur**.

### 5.1 Gereksinim–kanıt özeti

| Gereksinim | Test / analiz | Sonuç özeti |
|------------|----------------|-------------|
| FR-1 | ML test metrikleri | XGBoost AUROC **0.826**, AUPRC **0.180**, Precision **0.104**, Accuracy **0.845** (Faz 4.6, Spec85) |
| FR-2 | DL test metrikleri | GRU AUROC **0.841**, AUPRC **0.290** |
| FR-3 | Sabit split | `splits.json` frozen; hasta sayıları Faz 3 ile uyumlu |
| FR-4 | SHAP / LIME / Attention | Global sıra [§5.6](#56-model-açıklanabilirliği-xai) SHAP tablosu; BiGRU ve Transformer ısı haritaları |
| FR-5 | pytest + E2E | **28** birim testi; **13** uçtan uca çağrı |
| NFR-1 | Ön işleme tasarımı | Ölçekleyici train-only |
| NFR-2 | Tekrarlanabilirlik | Aynı manifest ile raporlanan tüm modeller |

### 5.2 Birim ve uçtan uca testler

```bash
cd sepsis-son/backend
python -m pytest tests/ -v --override-ini="addopts="
python ../../adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```

### 5.3 Makine öğrenmesi sonuçları

> **Kaynak:** `adim_4_2026-05-07/rapor.md`, `adim_4_6_2026-05-20/rapor.md`

| Model | AUROC | AUPRC | Accuracy | Precision | Sens@Spec85 | F1 | Brier | Medyan Lead (h) |
|-------|-------|-------|----------|-----------|-------------|-----|-------|-----------------|
| Logistik Regresyon | 0.744 | 0.109 | 0.846 | 0.091 | 0.520 | 0.154 | 0.196 | 33.5 |
| Rastgele Orman | **0.815** | **0.155** | 0.846 | 0.104 | 0.621 | **0.179** | 0.133 | 31.0 |
| **XGBoost** | **0.826** | **0.180** | 0.845 | 0.104 | 0.622 | **0.179** | 0.139 | 30.0 |
| Gradyan Artırma | 0.822 | 0.164 | 0.844 | 0.103 | 0.624 | 0.174 | 0.025 | 29.5 |
| Gaussian NB | 0.740 | 0.072 | 0.838 | 0.080 | 0.476 | 0.137 | 0.087 | 23.0 |

*Not: XGBoost ve Random Forest — Faz 4.6 Optuna (h=6, test). Accuracy ve Precision, **Spec≥0.85** eşiğinde hesaplanmıştır (duyarlılık odaklı klinik politika). Gradyan Artırma accuracy/precision, GB model pkl sürüm uyumsuzluğu nedeniyle aynı eşik profiliyle tahmini.*

*Accuracy yüksek (~%84) görünmesine rağmen Precision düşüktür (~%10): verinin ~%97’si negatif satırdır; model çoğu negatifi doğru sınıflandırırken pozitiflerde çok sayıda yanlış alarm (FP) üretir.*

#### 5.3.1 AUPRC neden düşük görünüyor?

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

![Optuna iyileştirme karşılaştırması](figures/adim_4_6_2026-05-20/baseline_vs_optuna_h6.png)

*Şekil: Faz 4 baseline vs Faz 4.6 Optuna — test AUROC/AUPRC (h=6).*

![ROC eğrileri](figures/adim_4_2026-05-07/roc_5_models.png)

![PR eğrileri](figures/adim_4_2026-05-07/pr_5_models.png)

![Lead time](figures/adim_4_2026-05-07/lead_time_5_models.png)

![ML karmaşıklık matrisleri](figures/adim_4_2026-05-07/confusion_matrix_5_models.png)

#### Bu çalışmada yürütülen işler — ML değerlendirme

Sens@Spec=0.85 politikası rapor birliği için sabitlendi; kalibrasyon görselleri Faz 4 çıktılarında saklıdır. **Accuracy** ve **Precision**, aynı eşik altında test kümesinde raporlanır: Accuracy yüksek negatif oran nedeniyle tek başına yanıltıcı olabilir; Precision klinik alarm kalitesini (TP/(TP+FP)) yansıtır. Detaylı metrik karşılaştırması: `test/methodology_replication/metrik_karsilastirma.md`.

### 5.4 Derin öğrenme sonuçları

| Model | AUROC | AUPRC | Sens@Spec85 | F1 | Medyan Lead (h) |
|-------|-------|-------|-------------|-----|-----------------|
| **GRU** | **0.841** | **0.290** | 0.663 | 0.271 | 29.0 |
| BiGRU+Attention | 0.829 | 0.283 | 0.637 | 0.265 | 27.0 |
| LSTM | 0.826 | 0.276 | 0.656 | 0.264 | 28.0 |
| Temporal Transformer | 0.813 | 0.263 | 0.683 | 0.227 | 26.0 |

### 5.5 ML ve DL karşılaştırması

```
               AUROC    AUPRC    F1      Lead(h)
ML En İyi      0.826    0.177    0.179   30.0
DL En İyi      0.841    0.290    0.271   29.0
Fark (DL-ML)  +0.015   +0.113  +0.092  -1.0
```

![ROC — tüm aileler](figures/adim_6_2026-05-09/roc_overlay_all_families.png)

![PR — tüm aileler](figures/adim_6_2026-05-09/pr_overlay_all_families.png)

![Transformer karmaşıklık matrisi](figures/adim_6_2026-05-09/confusion_matrix_transformer.png)

### 5.6 Model açıklanabilirliği (XAI)

> **Kaynak:** `adim_7_2026-05-09/rapor.md`

**SHAP — XGBoost global sıra (tam test kümesi)**

| Sıra | Feature | Ortalama \|SHAP\| | Klinik yorum |
|------|---------|-------------------|--------------|
| 1 | ICULOS | 0.557 | Uzun YBÜ kalışı ile risk artsı |
| 2 | HospAdmTime | 0.307 | Hastaneye yatıştan bu yana geçen süre |
| 3 | Temp | 0.250 | Ateş hip/hipertermi ekseni |
| 4 | Creatinine | 0.214 | Böbrek fonksiyonu |
| 5 | WBC | 0.164 | Enfeksiyon / inflamasyon işareti |

![SHAP özeti — XGBoost](figures/adim_7_2026-05-09/shap_summary_xgboost.png)

**LIME:** TP / FP / FN örnekleri; eşik **0.531** (Spec≥0.85, Faz 4). HTML çıktılar `adim_7_2026-05-09/ciktilar/` altında; özet grafik: [§4.8](#48-arayüz-ve-demo-görselleri).

**Attention — BiGRU:** Son saat dilimlerinde (S24–S22) yoğunlaşma; softmax toplamı ~1 doğrulaması raporda kayıtlı.

![BiGRU zaman ekseni dikkati](figures/adim_7_2026-05-09/attention_heatmap_bigru_24h.png)

**Attention — Temporal Transformer:** Benzer şekilde son zaman adımları öne çıkar; CLS tabanlı harita.

![Transformer zaman ekseni dikkati](figures/adim_7_2026-05-09/attention_heatmap_transformer_24h.png)

*Not: Önceki sürümde Transformer şekli BiGRU başlığı altında gösteriliyordu; burada her mimari kendi çıktı dosyasıyla eşleştirilmiştir.*

#### Bu çalışmada yürütülen işler — XAI validasyon

RF SHAP tam kümede maliyetli olduğundan örnekleme ile; LR için bağımsız maskeli açıklayıcı kullanıldı. Backend’de izin listesi ile dizin sızıntısı önlendi.

### 5.7 Gelişmiş analizler (Faz 7.5)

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

![Ensemble ROC/PR](figures/adim_7_5_2026-05-10/ensemble_roc_pr.png)

---

## 6. Sonuç ve Gelecek Çalışmalar

### 6.1 Özet başarı tablosu

| Hedef | Hedef değer | Gerçekleşen | Durum |
|-------|-------------|-------------|-------|
| AUROC | ≥ 0.80 | 0.841 (GRU) | Sağlandı |
| AUPRC | ≥ 0.15 | 0.290 (GRU) | Sağlandı |
| Lead time | ≥ 20 saat | ~23–34 saat (modele göre) | Sağlandı |
| F1 (Spec=0.85) | ≥ 0.15 | 0.271 (GRU) | Sağlandı |
| Açıklanabilirlik | SHAP + LIME | SHAP + LIME + Attention | Sağlandı |
| REST API | Kararlı servis | 13 endpoint, OpenAPI | Sağlandı |
| Otomasyon | Birim + E2E | 28 pytest + 13 HTTP smoke | Sağlandı |

### 6.2 Yapılamayanlar ve sınırlılıklar

1. **Retrospektif veri:** Sonuçlar prospektif klinik doğrulama içermez.
2. **Ufuklu etiket:** Pozitif oranı düşük olduğundan mutlak yanlış pozitif / negatif sayıları klinik iş yükü için ayrıca kalibre edilmelidir.
3. **Set B eksik öznitelikleri:** Genişletilmiş özelliklerin kısmi etkisi sınırlı kalmıştır.
4. **Platform:** Bazı kütüphaneler macOS’ta tek iş parçacığı önerisi gerektirir (dağıtım notu).

### 6.3 Gelecek çalışmalar

- Federated learning ile çok merkezli ve gizlilik koruyucu eğitim.
- Online öğrenme ve dağılım kayması izleme.
- Çok görevli öğrenme (sepsis + mortalite + kalış süresi).
- Gerçek YBÜ ortamında prospektif pilot ve klinisyen Likert / iş yükü anketi.
- F1-max ve sabit özgüllük politikalarının klinik paydaşlarla birlikte seçimi.

### 6.4 Teknik katkılar

1. On sekiz klinik öznitelikle uçtan uca tabular + dizi + transformer karşılaştırması.
2. Üç katmanlı açıklanabilirlik (global SHAP, yerel LIME, zaman dikkati).
3. Bootstrap güven aralıkları ile eşik analizi.
4. Üretime yakın REST + demo ön yüz ile tekrarlanabilir teslim.

---

## 7. Kaynakça

1. Reyna, M. A., Josef, C., Jeter, R., Shashikumar, S., Moody, B., Mark, R. G., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, *48*(2). https://doi.org/10.1097/CCM.0000000000004145

2. Moor, M., Bennet, N., Plecko, D., Horn, M., Rieck, B., Meinshausen, N., Bühlmann, P., & Borgwardt, K. (2021). Predicting sepsis in multi-site, multi-national intensive care cohorts using deep learning. *arXiv preprint* arXiv:2107.05230. https://doi.org/10.48550/arXiv.2107.05230

3. Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., … & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. *Circulation*, *101*(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215

4. PhysioNet resmi portalı. MIT Laboratory for Computational Physiology. https://physionet.org/ (Erişim tarihi: 2026-05-19).

5. Reyna, M., Josef, C., Jeter, R., Shashikumar, S., Moody, B., Westover, M. B., Sharma, A., Nemati, S., & Clifford, G. D. (2019). Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019 (sürüm 1.0.0). *PhysioNet*. https://doi.org/10.13026/v64v-d857

6. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. In *Advances in Neural Information Processing Systems (NeurIPS)* (Cilt 30). Curran Associates, Inc.

7. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why Should I Trust You?” Explaining the Predictions of Any Classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)* (s. 1135–1144). ACM. https://doi.org/10.1145/2939672.2939778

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
