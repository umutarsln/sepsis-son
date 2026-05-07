# Adim 1 Raporu — Kapsam, Altyapi, Literatur Ozeti

## Amac

Bu fazda sepsis-son projesinin kapsami netlestirilmis, calisma ortaminin
(Python 3.12, gerekli kutuphaneler, sepsis-son backend) calisir oldugu
dogrulanmis ve sepsis erken tahmini literaturunden 5 anahtar makale
ozetlenmistir. Ayrica `sepsis-final` referans havuzunda yeniden
kullanilabilecek varliklar (islenmis veri, hazir model, yardimci scriptler)
taranip her birine `al-degistir-kullan / incelenecek` kararlari atanmistir.
Cikti tezin Bolum 1 (Giris) ve Bolum 2 (Literatur) icin kaynak olusturur.

## Yontem

- Veri: PhysioNet 2019 ham PSV bu fazda **kapsam disi** (Faz 2'ye ertelendi).
  Sadece sepsis-final altindaki islenmis veri (`data/processed/processed_training_A.csv`,
  toplam 292 MB) ve ornek dosya (`data/raw/sepsis_sample.csv`) referans alindi.
- Parametreler: Bu faz model egitimi icermez; horizon=6, window=24, stride=6
  ve 18 feature'lik standart degerler tum sonraki fazlar icin sabitlendi
  (kaynak: `AGENTS.md`).
- Kod referansi:
  - `kod/verify_setup.py` — Python surumu, 10 paket, 3 referans veri yolu
    ve sepsis-son backend `/health` endpoint'i icin tek bir JSON ozeti uretir.
  - `kod/scan_reuse_assets.py` — 14 hedef kayit icin sabit listeli tarama;
    SHA1 (kisa) hash + boyut + onerilen karar.
  - `kod/draw_gantt.py` — 9 fazlik tahmini gun cizelgesi (toplam 29 gun).
- Yeni wrapper: bu faz dogrudan model wrapper icermez; tum scriptler
  `adim_1_2026-05-07/kod/` altinda kompakt `argparse + main()` yapisinda.
- Karar gerekceleri:
  - Backend smoke'u sepsis-son'un kendi `/health` endpoint'i uzerinden yapildi
    (proje "bagimsiz repo" ilkesine uygun).
  - Ham PSV indirme/Faz 2'ye ertelendi: bu fazda envanter ve literatur
    ureterek olceklenebilir bir baslangic saglandi.
  - Hazir model `.pkl`'leri `incelenecek` durumda birakildi; provenance
    Faz 4'te ayni split uzerinde dogrulanmadan reuse edilmeyecek
    (`30-ml-veri.mdc` "Hazir Model Tekrar Kullanim Kriteri").

## Bulgular

### Ortam Dogrulamasi (`ciktilar/setup_check.json`)

| Kontrol | Durum | Detay |
|---|---|---|
| Python | OK | 3.12.4 (>=3.10), macOS-15.0-arm64 |
| Paketler (10/10) | OK | pandas 2.2.3, numpy 1.26.4, scikit-learn 1.4.2, xgboost 3.1.1, torch 2.9.0, shap 0.50.0, fastapi 0.115.0, uvicorn 0.32.0, matplotlib 3.8.4, seaborn 0.13.2 |
| Veri yollari (3/3) | OK | `processed_training_A.csv` (292 MB), `sepsis_sample.csv` (1 MB), `artifacts/models` (24 kayit) |
| Backend `/health` | OK | `GET http://localhost:8000/health` -> 200, `{"status":"ok","service":"sepsis-son-backend"}` |
| Toplu durum | OK | `overall_ok=true` |

### Reuse Envanteri (`ciktilar/reuse_envanteri.json`, 14 kayit)

| Kategori | Kayit | Karar |
|---|---|---|
| islenmis_veri | `data/processed/processed_training_A.csv` | al-degistir-kullan |
| split | `data/processed/notebook_train_test_split_h6.json` | al-degistir-kullan |
| split | `data/processed/train_val_test_split.json` | incelenecek |
| rapor | `data/processed/summary_training_A.json` | incelenecek |
| model | `artifacts/models/{xgboost,lr,rf,gb,nb}_h6.pkl` (5) | incelenecek |
| esik | `artifacts/models/snapshot_thresholds.json` | al-degistir-kullan |
| metadata | `artifacts/models/snapshot_classics_meta.json` | incelenecek |
| script_referans | `scripts/build_inference_scaler.py` | al-degistir-kullan |
| script_referans | `scripts/build_snapshot_thresholds.py` | al-degistir-kullan |
| script_referans | `scripts/train_snapshot_classics.py` | al-degistir-kullan |

Karar dagilimi: `al-degistir-kullan` 6, `incelenecek` 8. Hicbir varlik
sifirdan yaz olarak isaretlenmedi (mevcut tum hedefler en azindan
referans degerinde gorunuyor).

### Literatur Ozeti (5 Anahtar Makale)

| # | Yazar (Yil) | Baslik / Yaklasim | Bizim Konumlandirma |
|---|---|---|---|
| 1 | Reyna et al. (2020) | PhysioNet/CinC Challenge 2019 — utility-based sepsis erken tahmin yarismasi, AUROC + utility fonksiyonu | Veri seti + degerlendirme protokolu icin temel referans (PhysioNet 2019, h=6 etiketleme) |
| 2 | Lauritsen et al. (2020) | BiGRU + Attention ile elektronik kayitlardan sepsis tahmini, NPV ve lead-time analizi | Faz 5'teki BiGRU+Attention mimarisi ve attention heatmap yorumlamasi icin dogrudan referans |
| 3 | Tipirneni & Reddy (2022) | STraTS — yapilandirilmamis ICU zaman serisi icin self-supervised Transformer | Faz 6 Temporal Transformer mimarisi ve PE/multi-head karsilastirmasi icin temel |
| 4 | Lundberg et al. (2020) | SHAP ile model-agnostik klinik aciklanabilirlik, kernel + tree explainer | Faz 7 SHAP global ranking + canli `/predict/snapshot` top-5 entegrasyonu icin yontem |
| 5 | Futoma et al. (2017) | Multi-task Gaussian Process + RNN ile sepsis erken tahmin, lead-time avantaji | Lead-time olcumunun klinik onemini ve RNN yaklasimlarini konumlandirir; Faz 5/6 lead-time analiz cercevesi |

Arastirma bosluğu (research gap): Literaturde modeller cogunlukla tek aile
(yalniz ML veya yalniz DL) icinde karsilastiriliyor; ML + DL + Transformer
(9 model) ailesini ayni hasta-stratify split uzerinde **canli, etkilesimli
explainability** ile sunan bir pipeline yaygin degildir. Sepsis-son bu
boslugu interaktif frontend demosu (snapshot + window inference + canli
SHAP top-5) ile doldurmayi hedefler.

### Grafikler

- `grafik_diagramlar/mimari_genel.png` (+ `.mmd`) — Veri → Onisleme → 9 model → Backend → Frontend uctan-uca akis.
- `grafik_diagramlar/gantt_zaman_cizelgesi.png` — 9 fazlik tahmini gun cubuk grafigi (toplam 29 gun).
- `grafik_diagramlar/tez_akis_semasi.png` (+ `.mmd`) — 9 tez bolumu × 9 faz eslesme akisi.

### Ozet Yorumu

Tum ortam ve veri kontrolleri PASS. 14 reuse kaydi cikartildi; hicbiri
sifirdan-yaz isaretli degil, ancak 8 kayit Faz 4'te provenance
dogrulamasina baglandi. Literatur 5 makale ile sepsis erken tahmin,
attention, Transformer ICU, SHAP klinik ve lead-time eksenlerini
kapsiyor; sonraki fazlar bu cerceveye yerlestirildi.

## Sorunlar / Cozumler

1. **Sorun**: PhysioNet 2019 ham PSV (`data/raw/training_setA/B`)
   sepsis-final altinda yok; yalnizca ornek CSV ve islenmis CSV mevcut.
   - **Cozum**: Ham PSV indirme adimi Faz 2 (EDA) basina ertelendi; bu
     fazda mevcut islenmis veri envanteri ile baslangic dokumantasyonu
     uretildi. Faz 2 detayinda ham veri varligi yeniden kontrol edilecek.
2. **Sorun**: Sepsis-son backend ilk olusturuldugunda iskelet halinde,
   uvicorn baslatilmadan `/health` ulasilamiyor.
   - **Cozum**: `verify_setup.py` calistirilmadan once
     `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ... uvicorn app.main:app
     --port 8000` komutu manuel baslatildi; sonrasinda `overall_ok=true`
     ve health 200 alindi (snapshot `setup_check.json` icinde).
3. **Sorun**: Mermaid CLI (`mmdc`) sistemde yuklu degildi.
   - **Cozum**: `npx --yes -p @mermaid-js/mermaid-cli mmdc` ile gecici
     surumu kullanilarak iki PNG render edildi; `.mmd` kaynaklari da
     repoya birakildi (Rule 50-grafik gerekliligi).

## Kararlar

- [x] Veri seti: PhysioNet 2019 (sadece). MIMIC-III/IV kapsam disi.
- [x] Model seti: 5 ML (LR + RF + XGBoost + GB + GaussianNB) + 3 DL
      (LSTM + GRU + BiGRU+Attention) + 1 Transformer = 9 model.
- [x] Sabit hyperparametreler: horizon=6, window=24, stride=6, 18-feature.
- [x] Backend: sepsis-son bagimsiz, `sepsis-son/backend/app/` altinda.
      Smoke kontrolleri sepsis-son backend'i uzerinden yapilir.
- [x] Hazir model `.pkl`'leri provenance dogrulamasi yapilmadan kullanilmaz.
- [x] Ham PSV indirme Faz 2'ye ertelendi; Faz 2 baslangicinda yeniden
      degerlendirilir.
- [x] Mermaid `.mmd` kaynagi + PNG render her ikisi de repoda tutulur.

## Tezde Karsiligi

- Bolum 1 (`THESIS_DOCUMENT.md`): Giris — Problem tanimi, motivasyon,
  hedefler. Mimari sema (`grafik_diagramlar/mimari_genel.png`) ve zaman
  cizelgesi (`gantt_zaman_cizelgesi.png`) Bolum 1.3 ve 1.4'te
  kullanilacak.
- Bolum 2 (`THESIS_DOCUMENT.md`): Literatur Taramasi — yukarida sunulan
  5 makale tablosu ve research gap paragrafi entegre edilecek.
- Sekil: Sekil 1.1 — Sistem Genel Bakis (`mimari_genel.png`),
  Sekil 1.2 — Calisma Plani (`gantt_zaman_cizelgesi.png`),
  Sekil 1.3 — Tez Bolum Akis (`tez_akis_semasi.png`).
- Tablo: Tablo 2.1 — 5 anahtar makale karsilastirma ozeti.
