# Adim 4.5 Raporu — Mevcut Sepsis Tespiti (h=0) + Horizon Karsilastirmasi

## Amac

Bu fazda Faz 4'teki ayni 5 ML modelinin (LR, RF, XGB, GB, NB) `SepsisLabel`
(anlik tespit, h=0) hedef degiskeniyle PhysioNet 2019 verisinde ne kadar performans
elde ettigini olcmek ve h=6 tahmin sonuclariyla karsilastirmak amaclanmistir.
Karsilastirma, sepsis-early-detection gibi mevcut tespite odaklanan calismalarin
neden yuksek AUROC raporladigini metodolojik olarak analiz eder. Bu faz tamamen
akademik/demonstratif olup backend degisikligi icermez.

## Yontem

Bu fazda **3 katman** analiz yapilmistir:

### Katman A — Temel h=0 (train_current_detection.py)
- Veri: PhysioNet 2019 setA+B, `data/processed/processed_setAB.csv`
- Hedef: `SepsisLabel` (h=0 — anlik sepsis mevcut mu?)
- Split: Faz 3 frozen splits (hasta bazli)
- Feature seti: 18 feature (Faz 4 ile birebir ayni)
- Pozitif oran: train=%1.81 (h=6: %2.71 — HorizonLabel daha genis pencere)
- Modeller: LR, RF, XGB, GB, NB — Faz 4 ile ayni hiperparametreler
- XGB: Faz 4 best params (max_depth=4, lr=0.05)

### Katman B — MICE Kontrolu
- Veri uzerinde NaN sayisi: **0** (Faz 3 ffill/bfill tam impute etti)
- Sonuc: MICE (IterativeImputer) atildi — etkisi sifir olacakti
- Bu bulgu tezdeki metodoloji aciklamasini destekler

### Katman C — SMOTE + Optuna (train_enhanced_h0.py)
- SMOTE: sampling_strategy=0.2 (54:1 → 5:1 dengeleme), 212807 sintetik pozitif uretildi
- Optuna XGB: 30 trial, Bayesian arama — best params bulundu
- Optuna RF: 20 trial — best params bulundu
- Not: hasta-bazli val/test uzerinde degerlendirme (orijinal, resample edilmemis)

## Bulgular

### Katman A — h=0 Temel Sonuclari (5 Model)

| Model | AUROC | AUPRC | Sens@Spec=0.85 | F1 | Brier |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0.743 | 0.071 | 0.521 | 0.110 | 0.197 |
| Rastgele Orman | 0.795 | 0.105 | 0.593 | 0.128 | 0.017 |
| XGBoost | **0.828** | **0.136** | 0.632 | 0.128 | 0.143 |
| Gradyan Artirma | 0.827 | 0.118 | **0.634** | 0.128 | **0.017** |
| Gaussian NB | 0.741 | 0.047 | 0.484 | 0.099 | 0.085 |

### Katman C — SMOTE + Optuna Sonuclari (LR / RF / XGB)

| Model | AUROC | AUPRC | Sens@Spec=0.85 | F1 |
|---|---|---|---|---|
| LR (SMOTE) | 0.743 | 0.071 | 0.520 | 0.110 |
| RF (SMOTE+Optuna) | 0.818 | 0.110 | 0.617 | 0.129 |
| XGB (SMOTE+Optuna) | 0.825 | 0.125 | 0.628 | 0.130 |

Optuna XGB best: n_estimators=325, max_depth=7, lr=0.012, subsample=0.62 — val AUROC=0.817
Optuna RF best: n_estimators=111, max_depth=10, min_samples_split=14 — val AUROC=0.808

### Ana 3-Yonlu Karsilastirma (AUROC)

| Model | h=6 (Tahmin) | h=0 (Temel) | h=0+SMOTE+Optuna | Ref (SMOTEENN) |
|---|---|---|---|---|
| LR | 0.744 | 0.743 | 0.743 | 0.897 |
| RF | 0.798 | 0.795 | **0.818** | 0.953 |
| XGB | 0.822 | 0.828 | 0.825 | **0.958** |

### Ana Bulgular

**Bulgu 1 — Horizon Farki Minimal**: h=0 ile h=6 arasindaki AUROC farki
±0.006'dan az; istatistiksel anlamsiz. Tahmin horizonu asil belirleyici degil.

**Bulgu 2 — SMOTE + Optuna Sinirli Etki (Hasta-Bazli Split ile)**:
SMOTE + Optuna eklendiginde RF 0.795 → 0.818 (+0.023) iyilesti; XGB ise
0.828 → 0.825 (-0.003) hafifce geriledi. Toplam iyilesme minimal.

**Bulgu 3 — MICE Etkisi Sifir**: Veri zaten ffill/bfill ile tam impute
edilmis, NaN=0. MICE eklenmesinin etkisi sifirdir.

**Temel Soru Yanitlandi**: sepsis-early-detection XGB=0.958 neden yuksek?
Cevap: Muhtemelen **satir-bazli split** — bir hastanin satirlari hem train hem
test'e dagiliyor. Bu, veri sizmasi olusturur ve metrikleri yapay sisirir.
Hasta-bazli split (bizim yontememiz) gercekci ama daha dusuk metrik uretir.

### Grafikler

- ROC h=0: `grafik_diagramlar/roc_5_models_h0.png`
- PR h=0: `grafik_diagramlar/pr_5_models_h0.png`
- Metrik bar: `grafik_diagramlar/metric_bar_h0.png`
- Confusion Matrix: `grafik_diagramlar/confusion_matrix_h0.png`
- **3-yonlu karsilastirma**: `grafik_diagramlar/horizon_comparison.png`
- Teknik etki: `grafik_diagramlar/technique_impact.png`

## Sorunlar / Cozumler

1. **SMOTEENN macOS threadpoolctl uyumsuzlugu**:
   - Hata: imblearn SMOTEENN, Anaconda threadpoolctl=2.2.0 ile AttributeError.
   - Cozum: `threadpoolctl` 3.6.0'a yukseltildi; SMOTEENN yerine SMOTE kullanildi.

2. **SMOTE tam 1:1 dengeleme pratik degil (54:1 oraninda)**:
   - Tam dengeleme 2.1M satirlik egitim seti olusturur.
   - Cozum: `sampling_strategy=0.2` → 5:1 oran, 1.28M satir (yonetilir boyut).

3. **MICE atlanmasi**: Veri NaN=0 oldugu icin etki sifirdir.
   - NaN kontrolu yapildi, sonuc metadata'ya yazildi.

4. **SMOTE + Optuna beklentinin altinda kaldi**:
   - Beklenen: AUROC ~0.93-0.95. Elde edilen: XGB 0.825, RF 0.818.
   - Kok neden: Hasta-bazli val/test split, SMOTE'dan gelen yapay metrik
     sismesini engeller. sepsis-early-detection'in yuksek AUROC'u muhtemelen
     **satir-bazli split** ile olusur — bu veri kaynamasina (data leakage) yol
     acar. Bizim metodolojimiz daha gercekci ama daha muhafazakar metrik uretir.

## Kararlar

- [x] h=6 tahmini (Faz 4) backend modeli olarak kullanilmaya devam edilecek
- [x] h=0 modelleri backend'e eklenmeyecek (sadece akademik karsilastirma)
- [x] **Ana bulgu**: Horizon farki minimal; SMOTE+Optuna etki sinirli (hasta-bazli split ile);
  asil fark muhtemelen veri bölme stratejisi (satir vs hasta bazli)
- [x] `horizon_comparison.png` 3-yonlu karsilastirmayla tez Bolum 4.3'e dahil edilecek
- [x] `technique_impact.png` temel vs SMOTE+Optuna etkisini gosteriyor
- [ ] Faz 5 (DL, windowed data) zamansal ozuntuler yakalayacagi icin
  flat ML'den anlamli sekilde ayrisacak

## Tezde Karsiligi

- Bolum 4.3 (`THESIS_DOCUMENT.md`): Baseline ML — Metodoloji Karsilastirmasi
- Sekil: `horizon_comparison.png` — h=0 vs h=6, referans cizgisiyle
- Tablo: h=0 sonuclari tablosu + h=0 vs h=6 karsilastirma tablosu
- Yorum: "Benzer calismalar (sepsis-early-detection) SMOTEENN, Optuna ve muhtemelen
  satir-bazli split ile ~0.95 AUROC bildirmistir; biz hasta-bazli split ve 18 feature ile daha
  muhafazakar ama gercekci bir degerlendirme sunuyoruz."
